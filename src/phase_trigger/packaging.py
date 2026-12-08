# Copyright 2026 Brando Marzio Sabatini
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Contract-strict VQCC submission validator and zip packager."""

from __future__ import annotations

import hashlib
import json
import re
import zipfile
from pathlib import Path
from typing import Any

import kickmix as km
import numpy as np

from phase_trigger.verifiers import (
    DFTHCSOS_MAX_LOADER_QUBITS,
    DFTHCSOS_REQUIRED_NPZ_KEYS,
)

ANGLE_RE = re.compile(r"^angle_k_(\d+)\.(kmb|kmx)$")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_submission_dir(sub_dir: str | Path) -> dict[str, Any]:
    """Validate a staged submission directory against every Kaggle VQCC file-contract rule."""
    root = Path(sub_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Submission directory not found: {root}")

    errors: list[str] = []
    manifest: dict[str, Any] = {"files": {}}

    # 1. invsqrt.kmb or invsqrt.kmx
    inv_files = [root / name for name in ("invsqrt.kmb", "invsqrt.kmx") if (root / name).exists()]
    if len(inv_files) != 1:
        errors.append(f"Expected exactly one of invsqrt.kmb/invsqrt.kmx, found {len(inv_files)}")
    else:
        p = inv_files[0]
        c = km.Circuit.from_file(str(p), format=p.suffix.lstrip("."))
        manifest["files"][p.name] = {
            "sha256": sha256_file(p),
            "bytes": p.stat().st_size,
            "num_qubits": c.num_qubits,
        }

    # 2. dqi.kmb or dqi.kmx
    dqi_files = [root / name for name in ("dqi.kmb", "dqi.kmx") if (root / name).exists()]
    if len(dqi_files) != 1:
        errors.append(f"Expected exactly one of dqi.kmb/dqi.kmx, found {len(dqi_files)}")
    else:
        p = dqi_files[0]
        c = km.Circuit.from_file(str(p), format=p.suffix.lstrip("."))
        manifest["files"][p.name] = {
            "sha256": sha256_file(p),
            "bytes": p.stat().st_size,
            "num_qubits": c.num_qubits,
        }

    # 3. dfthcsos/ directory
    chem_dir = root / "dfthcsos"
    if not chem_dir.is_dir():
        errors.append("Missing required folder: dfthcsos/")
    else:
        npz_path = chem_dir / "submission.npz"
        if not npz_path.exists():
            errors.append("Missing required file: dfthcsos/submission.npz")
        else:
            with np.load(npz_path) as data:
                missing_keys = [k for k in DFTHCSOS_REQUIRED_NPZ_KEYS if k not in data.files]
                if missing_keys:
                    errors.append(f"dfthcsos/submission.npz missing required keys: {missing_keys}")
                manifest["files"]["dfthcsos/submission.npz"] = {
                    "sha256": sha256_file(npz_path),
                    "bytes": npz_path.stat().st_size,
                    "keys": sorted(data.files),
                }

        angle_indices: list[int] = []
        for entry in sorted(chem_dir.iterdir()):
            if entry.name == "submission.npz":
                continue
            m = ANGLE_RE.match(entry.name)
            if not m:
                errors.append(f"Unexpected file in dfthcsos/: {entry.name}")
                continue
            idx = int(m.group(1))
            angle_indices.append(idx)
            c = km.Circuit.from_file(str(entry), format=entry.suffix.lstrip("."))
            if c.num_qubits > DFTHCSOS_MAX_LOADER_QUBITS:
                errors.append(
                    f"dfthcsos/{entry.name} exceeds {DFTHCSOS_MAX_LOADER_QUBITS} qubits ({c.num_qubits})"
                )
            manifest["files"][f"dfthcsos/{entry.name}"] = {
                "sha256": sha256_file(entry),
                "bytes": entry.stat().st_size,
                "num_qubits": c.num_qubits,
            }

        angle_indices.sort()
        expected = list(range(len(angle_indices)))
        if not angle_indices or angle_indices != expected:
            errors.append(
                f"dfthcsos angle_k_* files must be contiguous 0..N-1 with no gaps, got {angle_indices}"
            )

    manifest["valid"] = len(errors) == 0
    manifest["errors"] = errors
    return manifest


def package_submission_zip(
    sub_dir: str | Path,
    out_zip: str | Path,
    *,
    write_manifest: bool = True,
) -> dict[str, Any]:
    """Validate and package a staged submission directory into a Kaggle-ready submission.zip."""
    manifest = validate_submission_dir(sub_dir)
    if not manifest["valid"]:
        raise ValueError(f"Submission validation failed: {manifest['errors']}")

    root = Path(sub_dir)
    zip_path = Path(out_zip)
    zip_path.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel_name in sorted(manifest["files"].keys()):
            zf.write(root / rel_name, arcname=rel_name)

    manifest["zip_path"] = str(zip_path)
    manifest["zip_bytes"] = zip_path.stat().st_size
    manifest["zip_sha256"] = sha256_file(zip_path)

    if write_manifest:
        m_path = zip_path.with_suffix(".manifest.json")
        m_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    return manifest
