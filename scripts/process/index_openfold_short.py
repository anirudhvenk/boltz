"""Build a Boltz manifest for the local OpenFold short-monomer archive."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

from boltz.data.const import chain_type_ids, prot_letter_to_token

MGYP_ID = re.compile(r"MGYP[0-9]{12}")
AMINO_ACIDS = set(prot_letter_to_token) - {"-"}


def fasta_length(path: Path) -> int:
    """Read the length of a single ungapped protein FASTA record."""
    lines = [line.strip() for line in path.read_text(encoding="ascii").splitlines() if line.strip()]
    if not lines or not lines[0].startswith(">") or any(line.startswith(">") for line in lines[1:]):
        msg = f"Expected one FASTA sequence in {path}"
        raise ValueError(msg)
    sequence = "".join(lines[1:]).upper()
    if not sequence or set(sequence) - AMINO_ACIDS:
        msg = f"Invalid protein sequence in {path}"
        raise ValueError(msg)
    return len(sequence)


def build_manifest(root: Path) -> None:
    """Write a metadata-only manifest for entries with all required local files."""
    raw = root / "raw"
    preprocessed = root / "preprocessed"
    if not preprocessed.is_dir():
        msg = f"Missing OpenFold preprocessed directory {preprocessed}"
        raise FileNotFoundError(msg)
    counts = Counter()
    min_length = None
    max_length = 0
    output = root / "boltz_manifest.json"
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=root, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write('{"records":[\n')
            for entry in sorted(raw.iterdir()):
                if not MGYP_ID.fullmatch(entry.name) or not entry.is_dir():
                    continue
                entry_id = entry.name
                structure = preprocessed / entry_id / "structure.npz"
                alignment = entry / "concat_cfdb_uniref100_filtered.a3m.zst"
                try:
                    length = fasta_length(entry / f"{entry_id}.fa")
                    if not structure.stat().st_size or not alignment.stat().st_size:
                        counts["empty_file"] += 1
                        continue
                except FileNotFoundError:
                    counts["missing_file"] += 1
                    continue
                except ValueError:
                    counts["invalid_fasta"] += 1
                    continue
                record = {
                    "id": entry_id,
                    "structure": {"num_chains": 1, "num_interfaces": 0},
                    "chains": [{
                        "chain_id": 0,
                        "chain_name": "A",
                        "mol_type": chain_type_ids["PROTEIN"],
                        "cluster_id": entry_id,
                        "msa_id": entry_id,
                        "num_residues": length,
                        "valid": True,
                    }],
                    "interfaces": [],
                }
                if counts["written"]:
                    handle.write(",\n")
                json.dump(record, handle, separators=(",", ":"))
                counts["written"] += 1
                min_length = length if min_length is None else min(min_length, length)
                max_length = max(max_length, length)
            if not counts["written"]:
                msg = f"No complete OpenFold entries under {root}"
                raise ValueError(msg)
            handle.write("\n]}\n")
            handle.close()
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)

    print(f"Wrote {counts['written']:,} records to {output} ({min_length}–{max_length} residues)")  # noqa: T201
    print(  # noqa: T201
        f"Skipped {counts['missing_file']:,} with missing files, {counts['empty_file']:,} with empty files, "
        f"and {counts['invalid_fasta']:,} with invalid FASTA sequences."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path("data/openfold3_short"))
    build_manifest(parser.parse_args().root)
