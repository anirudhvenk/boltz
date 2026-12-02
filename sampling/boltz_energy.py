"""Evaluate a frozen Boltz-1 Cα energy at a fixed conditioning noise level."""

from pathlib import Path
from unittest.mock import patch

import torch
from fairscale.nn.checkpoint.checkpoint_activations import disable_checkpointing
from torch import nn

from boltz.model.models.boltz1 import Boltz1


def _energy_and_score(energy_fn, coordinates, create_graph=False):
    with torch.enable_grad():
        if not coordinates.requires_grad:
            coordinates = coordinates.detach().requires_grad_(True)
        energy = energy_fn(coordinates)
        (score,) = torch.autograd.grad(-energy.sum(), coordinates, create_graph=create_graph)
    return energy, score


class _FixedOutput(nn.Module):
    """Provide outputs evaluated once for the fixed sequence and noise level."""

    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, *args, **kwargs):
        return self.value


class _FixedAdaLN(nn.Module):
    def __init__(self, adaln, single):
        super().__init__()
        self.a_norm = adaln.a_norm
        conditioned = adaln.s_norm(single)
        self.gain = torch.sigmoid(adaln.s_scale(conditioned))
        self.bias = adaln.s_bias(conditioned)

    def forward(self, a, s):
        return self.gain * self.a_norm(a) + self.bias


class BoltzCaEnergy(nn.Module):
    """Freeze one checkpoint and condition on one unpadded Cα feature set."""

    def __init__(self, checkpoint_path, feats, starts_angstrom, *, device="cuda",
                 recycling_steps=None, use_kernels=None):
        super().__init__()
        checkpoint = torch.load(
            Path(checkpoint_path), map_location="cpu", mmap=True, weights_only=False
        )
        self.global_step = int(checkpoint["global_step"])
        hparams = dict(checkpoint["hyper_parameters"])
        self.recycling_steps = (
            int(hparams["validation_args"]["recycling_steps"])
            if recycling_steps is None else recycling_steps
        )
        if not isinstance(self.recycling_steps, int) or self.recycling_steps < 0:
            raise ValueError("recycling_steps must be a nonnegative integer.")
        ggf_loss_args = hparams.pop("ggf_loss_args", None)
        if ggf_loss_args is None:
            raise ValueError("Checkpoint must contain a GGF Boltz-1 energy model.")
        self.eval_time = float(ggf_loss_args["conditioning_sigma"])
        self.proposal = ggf_loss_args.get("proposal", "gaussian")
        if use_kernels is not None:
            hparams["use_kernels"] = use_kernels

        # Strict assignment adopts the memory-mapped weights without a CPU copy.
        with torch.device("meta"):
            model = Boltz1(**hparams, ggf_loss_args=None)
        model.load_state_dict(checkpoint["state_dict"], strict=True, assign=True)
        del checkpoint
        model.requires_grad_(False).eval()
        # Unused metric states and the diffusion zero buffer are nonpersistent.
        model._apply(
            lambda tensor: torch.zeros_like(tensor, device=device)
            if tensor.is_meta else tensor.to(device)
        )
        dtype = next(model.parameters()).dtype
        self._feats = {
            name: value.to(device) if torch.is_tensor(value) else value
            for name, value in feats.items()
        }
        mask = self._feats["token_pad_mask"]
        if mask.ndim != 2 or mask.shape[0] != 1 or not mask.bool().all():
            raise ValueError("Expected one feature set containing active Cα tokens.")
        self.n_atoms = mask.shape[1]
        starts = torch.as_tensor(starts_angstrom, dtype=dtype, device=device).detach()
        if starts.ndim != 3 or starts.shape[1:] != (self.n_atoms, 3) or not len(starts):
            raise ValueError("Expected coordinates shaped (replicas, Cα atoms, 3).")
        if not torch.isfinite(starts).all():
            raise ValueError("Starting coordinates must be finite.")
        self._replicas = len(starts)
        self.inference_batch_size = self._replicas

        diffusion = model.structure_module
        self.score_model = getattr(diffusion.score_model, "_orig_mod", diffusion.score_model)
        self._atom_to_token = self._feats["atom_to_token"].to(dtype).repeat_interleave(
            self._replicas, dim=0
        )
        sigma = starts.new_full((self._replicas,), self.eval_time)
        self._coordinate_scale = diffusion.c_in(sigma[:, None, None])
        self._times = diffusion.c_noise(sigma)
        self._cache = {}

        native_forward = diffusion.forward_energy

        def record_conditioning(*, ca_coords, sigma, feats, multiplicity, **conditioning):
            self._conditioning = conditioning
            return native_forward(
                ca_coords, sigma, feats, multiplicity=multiplicity, **conditioning
            )

        def native_full_energy(x):
            return model(
                self._feats,
                recycling_steps=self.recycling_steps,
                ca_coords=self._center(x),
                sigma=self.eval_time,
                diffusion_samples=self._replicas,
            )["energy"]

        with patch.object(diffusion, "forward_energy", side_effect=record_conditioning):
            native_start = _energy_and_score(native_full_energy, starts)

        def native_energy(x):
            return native_forward(
                self._center(x),
                self.eval_time,
                self._feats,
                multiplicity=self._replicas,
                **self._conditioning,
            )

        moved = starts.clone()
        moved[:, 0, 0] += 0.125
        native_moved = _energy_and_score(native_energy, moved)

        # Only the base conditioning is fixed. Query-dependent RBF features and
        # token attention bias still execute for every force evaluation.
        with torch.no_grad():
            single = self.score_model.single_conditioner(
                times=self._times,
                s_trunk=self._conditioning["s_trunk"].repeat_interleave(self._replicas, 0),
                s_inputs=self._conditioning["s_inputs"].repeat_interleave(self._replicas, 0),
            )
            pair = self.score_model.pairwise_conditioner(
                z_trunk=self._conditioning["z_trunk"],
                token_rel_pos_feats=self._conditioning["relative_position_encoding"],
            )
            shift = self.score_model.s_to_a_linear(single[0])
        self.score_model.single_conditioner = _FixedOutput(single)
        self.score_model.pairwise_conditioner = _FixedOutput(pair)
        self.score_model.s_to_a_linear = _FixedOutput(shift)
        self.eval()

        self._verification_coordinates = (starts.detach().clone(), moved.detach())
        self._token_conditioning_cached = False
        self._check_energy_and_score((native_start, native_moved))

    def _check_energy_and_score(self, reference):
        for native, coordinates in zip(reference, self._verification_coordinates):
            energy, score = self.energy_and_score(coordinates)
            torch.testing.assert_close(energy, native[0], rtol=1e-5, atol=1e-4)
            torch.testing.assert_close(score, native[1], rtol=1e-5, atol=1e-4)

    def cache_token_conditioning(self):
        """Precompute fixed token gains, biases and gates before graph capture."""
        if self._token_conditioning_cached:
            return
        reference = [self.energy_and_score(coords) for coords in self._verification_coordinates]
        single, _ = self.score_model.single_conditioner.value
        with torch.no_grad():
            for layer in self.score_model.token_transformer.layers:
                for block in (layer, layer.transition):
                    block.adaln = _FixedAdaLN(block.adaln, single)
                    block.output_projection = _FixedOutput(block.output_projection(single))
        self.score_model.eval()
        self._check_energy_and_score(reference)
        self._token_conditioning_cached = True

    @staticmethod
    def _center(coordinates):
        return coordinates - coordinates.mean(dim=1, keepdim=True)

    def energy(self, coordinates):
        """Return one dimensionless energy per replica for positions in Å."""
        if coordinates.shape != (self._replicas, self.n_atoms, 3):
            raise ValueError("Position shape must match the initialized replicas.")
        ca_coords = self._center(coordinates)
        atom_coords = torch.bmm(self._atom_to_token, ca_coords)
        with disable_checkpointing():
            return self.score_model(
                r_noisy=self._coordinate_scale * atom_coords,
                times=self._times,
                feats=self._feats,
                multiplicity=self._replicas,
                model_cache=self._cache,
                return_energy=True,
                ca_coords=ca_coords,
                **self._conditioning,
            )["energy"]

    def energy_and_score(self, coordinates, create_graph=False):
        """Return dimensionless energy and its negative Å gradient."""
        return _energy_and_score(self.energy, coordinates, create_graph=create_graph)
