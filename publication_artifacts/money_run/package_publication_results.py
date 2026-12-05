#!/usr/bin/env python3
"""Package compact, audit-ready results without bulky intermediate PT frames."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def package(results_dir: Path, output_dir: Path) -> dict:
    metadata_path = results_dir / "money_run_results.json"
    arrays_path = results_dir / "money_run_arrays.npz"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("status") != "complete":
        raise ValueError("Only complete benchmark results can be packaged")

    output_dir.mkdir(parents=True, exist_ok=True)
    packed_arrays = output_dir / "money_run_arrays.npz"
    retained, omitted = [], []
    with ZipFile(arrays_path, "r") as source, ZipFile(
        packed_arrays, "w", compression=ZIP_DEFLATED, compresslevel=6
    ) as target:
        for member in source.infolist():
            if "_aligned_frame_" in member.filename:
                omitted.append(member.filename)
                continue
            target.writestr(member.filename, source.read(member.filename))
            retained.append(member.filename)

    packed_metadata = output_dir / "money_run_results.json"
    packed_metadata.write_bytes(metadata_path.read_bytes())
    manifest = {
        "schema_version": 1,
        "source_results": str(results_dir),
        "source_sha256": {
            metadata_path.name: sha256(metadata_path),
            arrays_path.name: sha256(arrays_path),
        },
        "packed_sha256": {
            packed_metadata.name: sha256(packed_metadata),
            packed_arrays.name: sha256(packed_arrays),
        },
        "status": "complete",
        "case_count": len(metadata["test_cases"]),
        "case_waiting_time_slices": sum(len(c["waiting_times"]) for c in metadata["test_cases"]),
        "n_omega": metadata["runtime"]["n_omega_actual"],
        "retained_array_count": len(retained),
        "omitted_array_count": len(omitted),
        "omitted_array_pattern": "*_aligned_frame_{real,imag}.npy",
        "omission_reason": (
            "Intermediate aligned PT frame stacks are recomputable and not used by the figures. "
            "All spectra, SAKE orders, PT transport maps, principal angles, frequency grid, "
            "and metadata metrics/timings are retained. The full source archive remains in "
            "the original results directory."
        ),
    }
    manifest_path = output_dir / "publication_bundle_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(package(args.results_dir, args.output_dir), indent=2))


if __name__ == "__main__":
    main()
