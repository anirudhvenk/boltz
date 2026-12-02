import argparse
import hashlib
import logging
import os
import random
import string
import sys
import traceback
from collections.abc import Iterator
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Optional, TextIO

if __name__ == "__main__":
    if not __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    if any(arg == "--config" or arg.startswith("--config=") for arg in sys.argv[1:]):
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ.setdefault(name, "2")

import hydra
import pytorch_lightning as pl
import torch
import torch.multiprocessing
from omegaconf import DictConfig, ListConfig, OmegaConf
from pytorch_lightning import LightningModule
from pytorch_lightning.callbacks.model_checkpoint import ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.plugins.io import TorchCheckpointIO
from pytorch_lightning.strategies import DDPStrategy
from pytorch_lightning.utilities import rank_zero_only

from boltz.data.module.training import BoltzTrainingDataModule, DataConfig

if __package__:
    from .run_layout import TRAINING_OUT, allocate_run_dir, load_training_config
else:
    from run_layout import TRAINING_OUT, allocate_run_dir, load_training_config

RUN_DIR_ENV = "BOLTZ_TRAIN_RUN_DIR"


def _run_dir(config_path: Path, resume: Optional[str]) -> Path:
    reserved = os.environ.get("BOLTZ_SLURM_RUN_DIR")
    if reserved:
        run_dir = Path(reserved).resolve()
        if run_dir.parent.parent != TRAINING_OUT.resolve() or not run_dir.is_dir():
            msg = f"Invalid reserved Slurm run directory: {run_dir}"
            raise ValueError(msg)
        return run_dir

    inherited = os.environ.get(RUN_DIR_ENV)
    if inherited and int(os.environ.get("LOCAL_RANK", "0")) > 0:
        return Path(inherited)

    # Externally launched ranks share a FileStore. Lightning subprocesses
    # inherit the directory from the parent instead.
    env = os.environ
    world_size = int(env.get("WORLD_SIZE", "1"))
    launch = None
    if world_size > 1 and "RANK" in env:
        launch = (
            env.get("TORCHELASTIC_RUN_ID"),
            env.get("TORCHELASTIC_RESTART_COUNT"),
            env.get("MASTER_ADDR"),
            env.get("MASTER_PORT"),
        )
    elif env.get("SLURM_STEP_ID") not in (None, "batch", "extern"):
        world_size = int(env.get("SLURM_NTASKS", "1"))
        if world_size > 1 and "SLURM_PROCID" in env:
            launch = (env["SLURM_JOB_ID"], env["SLURM_STEP_ID"], env.get("SLURM_RESTART_COUNT"))
    if launch is None:
        return allocate_run_dir(config_path, resume, TRAINING_OUT)

    TRAINING_OUT.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(repr((config_path.resolve(), launch)).encode()).hexdigest()[:24]
    store = torch.distributed.FileStore(str(TRAINING_OUT / f".launch-{key}"), world_size)
    store.set_timeout(timedelta(minutes=2))
    if rank_zero_only.rank == 0:
        store.set("run_dir", str(allocate_run_dir(config_path, resume, TRAINING_OUT)))
    return Path(store.get("run_dir").decode())


class _Tee:
    def __init__(self, stream: TextIO, log: TextIO) -> None:
        self.stream = stream
        self.log = log

    def write(self, message: str) -> int:
        self.log.write(message)
        return self.stream.write(message)

    def flush(self) -> None:
        self.log.flush()
        self.stream.flush()

    def __getattr__(self, name: str) -> Any:
        return getattr(self.stream, name)


@contextmanager
def _console_log(path: Path) -> Iterator[None]:
    with path.open("a", encoding="utf-8", buffering=1) as log:
        streams = {sys.stdout: _Tee(sys.stdout, log), sys.stderr: _Tee(sys.stderr, log)}
        handlers = {}
        for name in (None, "pytorch_lightning", "lightning_fabric"):
            for handler in logging.getLogger(name).handlers:
                if isinstance(handler, logging.StreamHandler) and handler.stream in streams:
                    handlers[handler] = handler.setStream(streams[handler.stream])
        try:
            with redirect_stdout(streams[sys.stdout]), redirect_stderr(streams[sys.stderr]):
                yield
        except BaseException:
            traceback.print_exc(file=log)
            raise
        finally:
            for handler, stream in handlers.items():
                handler.setStream(stream)


def _save_run_config(config: DictConfig, run_dir: Path) -> None:
    path = run_dir / "run.yaml"
    if path.exists():
        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%S-%fZ")
        path = run_dir / f"resume_{timestamp}.yaml"
    with path.open("x", encoding="utf-8") as file:
        OmegaConf.save(config, file, resolve=True)


class _IntervalModelCheckpoint(ModelCheckpoint):
    """Apply the configured interval to both ranked and last checkpoints."""

    def on_train_epoch_end(self, trainer: pl.Trainer, pl_module: LightningModule) -> None:
        if self.every_n_epochs and (trainer.current_epoch + 1) % self.every_n_epochs == 0:
            super().on_train_epoch_end(trainer, pl_module)

    def on_validation_end(self, trainer: pl.Trainer, pl_module: LightningModule) -> None:
        if self.every_n_epochs and (trainer.current_epoch + 1) % self.every_n_epochs == 0:
            super().on_validation_end(trainer, pl_module)

    def _save_last_checkpoint(self, trainer: pl.Trainer, monitor_candidates: dict) -> None:
        if self.save_last == "link":
            # A numbered checkpoint captures callback state before the link is updated.
            self.last_model_path = self.format_checkpoint_name(monitor_candidates, self.CHECKPOINT_NAME_LAST)
        super()._save_last_checkpoint(trainer, monitor_candidates)


class _StreamingCheckpointIO(TorchCheckpointIO):
    """Stream a managed checkpoint to disk before publishing it atomically."""

    def save_checkpoint(self, checkpoint: dict[str, Any], path: str, storage_options: Any = None) -> None:
        if storage_options is not None:
            return super().save_checkpoint(checkpoint, path, storage_options)
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=destination.parent, prefix=".checkpoint-", delete=False) as file:
            temporary = Path(file.name)
            try:
                torch.save(checkpoint, file)
                file.close()
                temporary.replace(destination)
            finally:
                temporary.unlink(missing_ok=True)


@dataclass
class TrainConfig:
    """Train configuration.

    Attributes
    ----------
    data : DataConfig
        The data configuration.
    model : ModelConfig
        The model configuration.
    output : str
        The output directory.
    trainer : Optional[dict]
        The trainer configuration.
    resume : Optional[str]
        The resume checkpoint.
    pretrained : Optional[str]
        The pretrained model.
    disable_checkpoint : bool
        Disable checkpoint.
    stream_local_checkpoints : bool
        Write local checkpoints without buffering the whole file in host memory.
    matmul_precision : Optional[str]
        The matmul precision.
    find_unused_parameters : Optional[bool]
        Find unused parameters.
    save_top_k : Optional[int]
        Save top k checkpoints.
    checkpoint_filename : Optional[str]
        Filename template for saved checkpoints.
    checkpoint_monitor : Optional[str]
        Metric used to rank checkpoints.
    checkpoint_every_n_epochs : Optional[int]
        Save checkpoints every N epochs. Defaults to one epoch.
    checkpoint_every_n_train_steps : Optional[int]
        Save checkpoints every N optimizer steps instead of at epoch end.
    validation_only : bool
        Run validation only.
    debug : bool
        Debug mode.
    strict_loading : bool
        Fail on mismatched checkpoint weights.
    load_confidence_from_trunk: Optional[bool]
        Load pre-trained confidence weights from trunk.

    """

    data: DataConfig
    model: LightningModule
    output: str
    trainer: Optional[dict] = None
    resume: Optional[str] = None
    pretrained: Optional[str] = None
    disable_checkpoint: bool = False
    stream_local_checkpoints: bool = False
    matmul_precision: Optional[str] = None
    find_unused_parameters: Optional[bool] = False
    save_top_k: Optional[int] = 1
    checkpoint_filename: Optional[str] = None
    checkpoint_monitor: Optional[str] = "val/lddt"
    checkpoint_every_n_epochs: Optional[int] = None
    checkpoint_every_n_train_steps: Optional[int] = None
    validation_only: bool = False
    debug: bool = False
    strict_loading: bool = True
    load_confidence_from_trunk: Optional[bool] = False


def train(raw_config: str, args: list[str]) -> None:
    """Run training.

    Parameters
    ----------
    raw_config : str
        The input yaml configuration.
    args : list[str]
        Any command line overrides.

    """
    config_path = Path(raw_config)
    config = load_training_config(config_path, args)
    run_dir = _run_dir(config_path, config.get("resume"))
    config.output = str(run_dir)

    inherited = os.environ.get(RUN_DIR_ENV)
    os.environ[RUN_DIR_ENV] = str(run_dir)
    rank = rank_zero_only.rank
    log_name = "train.log" if rank == 0 else f"train.rank{rank}.log"
    try:
        with _console_log(run_dir / log_name):
            if rank == 0:
                print(f"Training run directory {run_dir}", flush=True)
                _save_run_config(config, run_dir)
            _train(config)
    finally:
        if inherited is None:
            os.environ.pop(RUN_DIR_ENV, None)
        else:
            os.environ[RUN_DIR_ENV] = inherited


def _train(raw_config: DictConfig) -> None:  # noqa: C901
    # Instantiate the task
    cfg = hydra.utils.instantiate(raw_config)
    cfg = TrainConfig(**cfg)

    # Set matmul precision
    if cfg.matmul_precision is not None:
        torch.set_float32_matmul_precision(cfg.matmul_precision)

    # Create trainer dict
    trainer = dict(cfg.trainer or {})
    trainer.setdefault("reload_dataloaders_every_n_epochs", 1)
    if cfg.stream_local_checkpoints:
        plugins = trainer.get("plugins")
        if not isinstance(plugins, (list, ListConfig)):
            plugins = [] if plugins is None else [plugins]
        trainer["plugins"] = [*plugins, _StreamingCheckpointIO()]

    devices = trainer.get("devices", 1)

    # Create objects
    data_config = DataConfig(**cfg.data)
    data_module = BoltzTrainingDataModule(data_config)
    model_module = cfg.model

    if cfg.pretrained and not cfg.resume:
        # Load the pretrained weights into the confidence module
        if cfg.load_confidence_from_trunk:
            checkpoint = torch.load(cfg.pretrained, map_location="cpu")

            # Modify parameter names in the state_dict
            new_state_dict = {}
            for key, value in checkpoint["state_dict"].items():
                if not key.startswith("structure_module") and not key.startswith(
                    "distogram_module"
                ):
                    new_key = "confidence_module." + key
                    new_state_dict[new_key] = value
            new_state_dict.update(checkpoint["state_dict"])

            # Update the checkpoint with the new state_dict
            checkpoint["state_dict"] = new_state_dict

            # Save the modified checkpoint
            random_string = "".join(
                random.choices(string.ascii_lowercase + string.digits, k=10)
            )
            file_path = os.path.dirname(cfg.pretrained) + "/" + random_string + ".ckpt"
            print(
                f"Saving modified checkpoint to {file_path} created by broadcasting trunk of {cfg.pretrained} to confidence module."
            )
            torch.save(checkpoint, file_path)
        else:
            file_path = cfg.pretrained

        print(f"Loading model from {file_path}")
        model_module = type(model_module).load_from_checkpoint(
            file_path, map_location="cpu", strict=False, **(model_module.hparams)
        )
        cfg.model = model_module

        if cfg.load_confidence_from_trunk:
            os.remove(file_path)

    # Create checkpoint callback
    callbacks = []
    dirpath = cfg.output
    if not cfg.disable_checkpoint:
        epochs = cfg.checkpoint_every_n_epochs
        steps = cfg.checkpoint_every_n_train_steps
        intervals = [interval for interval in (epochs, steps) if interval is not None]
        if len(intervals) > 1 or any(type(interval) is not int or interval < 1 for interval in intervals):
            msg = "Set at most one checkpoint interval, using a positive integer."
            raise ValueError(msg)
        link_last = cfg.save_top_k == -1 and cfg.checkpoint_monitor is None
        checkpoint_type = _IntervalModelCheckpoint if intervals or link_last else ModelCheckpoint
        mc = checkpoint_type(
            dirpath=Path(dirpath) / "checkpoints",
            filename=cfg.checkpoint_filename,
            auto_insert_metric_name=cfg.checkpoint_filename is None,
            monitor=cfg.checkpoint_monitor,
            save_top_k=cfg.save_top_k,
            save_last="link" if link_last else True,
            mode="max",
            every_n_epochs=epochs,
            every_n_train_steps=steps,
        )
        callbacks = [mc]

    logger = TensorBoardLogger(save_dir=dirpath, name="tensorboard", version="")

    # Set up trainer
    strategy = "auto"
    if trainer.get("num_nodes", 1) > 1 or (isinstance(devices, int) and devices > 1) or (
        isinstance(devices, (list, ListConfig)) and len(devices) > 1
    ):
        strategy = DDPStrategy(find_unused_parameters=cfg.find_unused_parameters)

    trainer = pl.Trainer(
        default_root_dir=str(dirpath),
        strategy=strategy,
        callbacks=callbacks,
        logger=logger,
        enable_checkpointing=not cfg.disable_checkpoint,
        **trainer,
    )

    if not cfg.strict_loading:
        model_module.strict_loading = False

    if cfg.validation_only:
        trainer.validate(
            model_module,
            datamodule=data_module,
            ckpt_path=cfg.resume,
        )
    else:
        trainer.fit(
            model_module,
            datamodule=data_module,
            ckpt_path=cfg.resume,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Launch Boltz training.")
    parser.add_argument("--config", help="Path to the training YAML")
    parser.add_argument("args", nargs="*", metavar="key=value")
    args = parser.parse_args()
    if args.config is None:
        if not args.args:
            parser.error("provide a configuration path with --config or as the first argument")
        args.config = args.args.pop(0)
    train(args.config, args.args)
