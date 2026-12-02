"""Read OpenFold ShortMonomers as Boltz-1 structure and MSA inputs."""

import pickle
from dataclasses import replace
from importlib.util import find_spec
from itertools import chain
from pathlib import Path

import numpy as np
from rdkit.Chem.rdchem import Mol

from boltz.data import const
from boltz.data.parse.a3m import _parse_a3m
from boltz.data.parse.schema import parse_boltz_schema
from boltz.data.types import MSA, Input, Record, Structure


class OpenFoldMonomers:
    """Adapt a local OpenFold ShortMonomers tree on demand."""

    def __init__(self, root: Path, ccd_path: Path, max_msa_rows: int) -> None:
        """Configure the dataset and verify its required local inputs."""
        if find_spec("zstandard") is None:
            msg = "Install boltz[openfold] to load OpenFold ShortMonomers."
            raise ImportError(msg)
        for directory in (root / "raw", root / "preprocessed"):
            if not directory.is_dir():
                msg = f"Missing OpenFold ShortMonomers directory: {directory}"
                raise FileNotFoundError(msg)
        if not ccd_path.is_file():
            msg = f"Missing Boltz CCD file: {ccd_path}"
            raise FileNotFoundError(msg)
        if not 1 <= max_msa_rows <= np.iinfo(np.int16).max + 1:
            msg = "OpenFold max_msa_rows must be between 1 and 32768."
            raise ValueError(msg)
        self.root = root
        self.ccd_path = ccd_path
        self.max_msa_rows = max_msa_rows
        self._ccd: dict[str, Mol] | None = None

    def load(self, record: Record) -> Input:
        """Return a validated structure and its query-aligned MSA."""
        if (
            len(record.chains) != 1
            or record.chains[0].chain_id != 0
            or record.chains[0].mol_type != const.chain_type_ids["PROTEIN"]
            or record.chains[0].msa_id != record.id
        ):
            msg = f"{record.id}: expected one protein chain with its own MSA."
            raise ValueError(msg)

        target_dir = self.root / "raw" / record.id
        sequence = self._load_sequence(target_dir / f"{record.id}.fa")
        if len(sequence) != record.chains[0].num_residues:
            msg = f"{record.id}: FASTA length disagrees with the manifest."
            raise ValueError(msg)

        if self._ccd is None:
            with self.ccd_path.open("rb") as stream:
                ccd = pickle.load(stream)  # noqa: S301
            protein_names = set(const.prot_letter_to_token.values()) - {"-"}
            self._ccd = {name: ccd[name] for name in protein_names}

        protein = {"id": record.chains[0].chain_name, "sequence": sequence, "msa": -1}
        target = parse_boltz_schema(
            record.id,
            {"sequences": [{"protein": protein}]},
            self._ccd,
        )
        structure = self._load_coordinates(
            self.root / "preprocessed" / record.id / "structure.npz",
            target.structure,
        )
        msa_path = target_dir / "concat_cfdb_uniref100_filtered.a3m.zst"
        msa = self._load_msa(msa_path, sequence)
        return Input(structure, {0: msa}, record, target.residue_constraints)

    @staticmethod
    def _load_sequence(path: Path) -> str:
        lines = [line.strip() for line in path.read_text().splitlines() if line.strip()]
        if not lines or not lines[0].startswith(">") or any(
            line.startswith(">") for line in lines[1:]
        ):
            msg = f"{path}: expected one protein FASTA record."
            raise ValueError(msg)
        sequence = "".join(lines[1:]).upper()
        if (
            not sequence
            or "-" in sequence
            or set(sequence) - const.prot_letter_to_token.keys()
        ):
            msg = f"{path}: invalid FASTA sequence."
            raise ValueError(msg)
        return sequence

    @staticmethod
    def _load_coordinates(path: Path, structure: Structure) -> Structure:
        with np.load(path, allow_pickle=False) as source:
            coords = source["coord"]
            indices = source["res_id"] - 1
            residue_names = source["res_name"]
            atom_names = source["atom_name"]
            chain_ids = source["chain_id"]
            insertions = source["ins_code"]

        if (
            not len(indices)
            or coords.shape != (len(indices), 3)
            or np.unique(chain_ids).size != 1
            or np.any(insertions != "")
            or indices.min() < 0
            or indices.max() >= len(structure.residues)
            or not np.isfinite(coords).all()
        ):
            msg = f"{path}: invalid monomer coordinates or residue indices."
            raise ValueError(msg)

        expected_names = structure.residues["name"][indices]
        observed_names = np.where(residue_names == "MSE", "MET", residue_names)
        if not np.array_equal(expected_names, observed_names):
            msg = f"{path}: structure residues disagree with the FASTA sequence."
            raise ValueError(msg)

        positions = {}
        for index, residue, atom, coord in zip(
            indices, residue_names, atom_names, coords, strict=True
        ):
            atom = str(atom).strip()
            if residue == "MSE" and atom == "SE":
                atom = "SD"
            key = (index, atom)
            if key in positions:
                msg = f"{path}: duplicate {atom} at residue {index + 1}."
                raise ValueError(msg)
            positions[key] = coord

        atoms = structure.atoms.copy()
        residues = structure.residues.copy()
        atoms["is_present"] = False
        for index, residue in enumerate(residues):
            offset = residue["atom_idx"]
            ref_atoms = const.ref_atoms[residue["name"]]
            for atom_index, atom_name in enumerate(ref_atoms, start=offset):
                coord = positions.get((index, atom_name))
                if coord is not None:
                    atoms["coords"][atom_index] = coord
                    atoms["is_present"][atom_index] = True
            residue_atoms = slice(offset, offset + residue["atom_num"])
            residue["is_present"] = atoms["is_present"][residue_atoms].any()
        if not atoms["is_present"][residues["atom_center"]].any():
            msg = f"{path}: no resolved Cα coordinates."
            raise ValueError(msg)
        return replace(structure, atoms=atoms, residues=residues)

    def _load_msa(self, path: Path, sequence: str) -> MSA:
        import zstandard  # noqa: PLC0415

        with zstandard.open(path, "rt", encoding="utf-8") as stream:
            lines = (
                line for line in stream if line.strip() and not line.lstrip().startswith("#")
            )
            header = next(lines, "")
            query = next(lines, "")
            if not header.startswith(">") or query.strip() != sequence:
                msg = f"{path}: MSA query disagrees with the FASTA sequence."
                raise ValueError(msg)
            msa = _parse_a3m(chain((header, query), lines), None, self.max_msa_rows)

        rows = msa.sequences
        if not np.all(rows["res_end"] - rows["res_start"] == len(sequence)):
            msg = f"{path}: MSA rows disagree with the FASTA length."
            raise ValueError(msg)
        return msa
