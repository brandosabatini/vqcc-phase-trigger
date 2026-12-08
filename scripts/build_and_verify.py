#!/usr/bin/env python3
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
"""End-to-end build, multi-salt verify, and Kaggle packaging CLI for vqcc-phase-trigger."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from phase_trigger.dfthcsos_compiler import run_synthetic_dfthcsos_demo
from phase_trigger.dqi_compiler import DqiConfig, build_dqi_circuit
from phase_trigger.invsqrt_compiler import InvSqrtConfig, build_invsqrt_circuit
from phase_trigger.packaging import package_submission_zip
from phase_trigger.verifiers import (
    REFERENCE_COSTS,
    clopper_pearson_ucb,
    dqi_repetition_factor,
    verify_dqi,
    verify_invsqrt,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build, verify, and package vqcc-phase-trigger circuits."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "artifacts" / "submission_staged",
        help="Staging directory for submission artifacts.",
    )
    parser.add_argument(
        "--zip-out",
        type=Path,
        default=ROOT / "artifacts" / "submission.zip",
        help="Output path for validated submission.zip.",
    )
    parser.add_argument(
        "--invsqrt-stride",
        type=int,
        default=1,
        help="Stride across x in [1, 3,133,452] (1 = exhaustive across all 3,133,452 inputs).",
    )
    parser.add_argument(
        "--invsqrt-shots",
        type=int,
        default=4,
        help="Shots per x for invsqrt verification (official = 64).",
    )
    parser.add_argument(
        "--dqi-shots",
        type=int,
        default=128,
        help="Random shots for local DQI verification (official = 102,400).",
    )
    parser.add_argument(
        "--salts",
        type=str,
        default=",phase-trigger-s1",
        help="Comma-separated Fiat-Shamir salts to audit.",
    )
    parser.add_argument(
        "--skip-dqi",
        action="store_true",
        help="Reuse existing dqi.kmb in out-dir if already built.",
    )
    args = parser.parse_args()

    salts = args.salts.split(",")
    stage = args.out_dir
    stage.mkdir(parents=True, exist_ok=True)
    report: dict = {"salts": salts, "tasks": {}}

    # 1. Benchmark I: invsqrt (RG-PhaseFold)
    print("=== [1/3] Building Benchmark I: invsqrt (RG-PhaseFold) ===", flush=True)
    t0 = time.time()
    inv_cfg = InvSqrtConfig()
    inv_circ, inv_tables = build_invsqrt_circuit(inv_cfg)
    inv_path = stage / "invsqrt.kmb"
    inv_circ.to_file(str(inv_path), format="kmb")
    print(
        f"Built invsqrt.kmb in {time.time() - t0:.2f}s | Q={inv_circ.num_qubits} | "
        f"ops={inv_circ.operation_statistics().num_instructions:,}",
        flush=True,
    )

    inv_runs = []
    for salt in salts:
        r = verify_invsqrt(
            inv_path,
            shots_per_x=args.invsqrt_shots,
            sample_stride=args.invsqrt_stride,
            batch_size=256,
            salt=salt,
        )
        inv_runs.append({"salt": salt, **asdict(r)})
        print(
            f"  [salt={salt!r}] {r.status} | Q={r.num_qubits} | Toff={r.toffoli_per_shot:.1f} | "
            f"rot={r.rotation_count:.0f} | Score={r.score:,.1f} | Ratio={r.ratio_vs_ref:.2f}x | "
            f"max_rel={r.max_rel_error:.3e} | fails={r.failures}/{r.total_shots}",
            flush=True,
        )
        if r.status != "PASS":
            print("ERROR: invsqrt failed verification!", file=sys.stderr)
            return 1
    report["tasks"]["invsqrt"] = {"config": asdict(inv_cfg), "runs": inv_runs}

    # 2. Benchmark II: dqi (CMS-Trigger-RS)
    print("\n=== [2/3] Building Benchmark II: dqi (CMS-Trigger-RS) ===", flush=True)
    dqi_path = stage / "dqi.kmb"
    dqi_cfg = DqiConfig()
    if args.skip_dqi and dqi_path.exists():
        print(f"Reusing existing {dqi_path}", flush=True)
    else:
        t0 = time.time()
        dqi_circ = build_dqi_circuit(dqi_cfg)
        dqi_circ.to_file(str(dqi_path), format="kmb")
        st = dqi_circ.operation_statistics()
        print(
            f"Built dqi.kmb in {time.time() - t0:.2f}s | Q={dqi_circ.num_qubits} | "
            f"Toff={st.num_toffoli_like:,} | ops={st.num_instructions:,}",
            flush=True,
        )

    dqi_runs = []
    for salt in salts[:1]:  # Full 54M-gate simulation per salt
        r = verify_dqi(dqi_path, num_shots=args.dqi_shots, batch_size=64, salt=salt)
        eps_proj = clopper_pearson_ucb(r.total_failures, 102_400)
        R_proj = dqi_repetition_factor(eps_proj)
        score_proj = R_proj * (r.num_qubits**2) * r.toffoli_per_shot
        ratio_proj = REFERENCE_COSTS["dqi"] / score_proj
        dqi_runs.append(
            {
                "salt": salt,
                **asdict(r),
                "projected_102400_score": score_proj,
                "projected_102400_ratio": ratio_proj,
            }
        )
        print(
            f"  [salt={salt!r}] val_err={r.value_errors} ph_err={r.phase_errors}/{r.total_shots} | "
            f"Q={r.num_qubits} | Toff={r.toffoli_per_shot:,.0f} | "
            f"Projected 102.4k Score={score_proj:,.1f} ({ratio_proj:.2f}x)",
            flush=True,
        )
        if r.total_failures > 0:
            print("WARNING: non-zero local DQI failures observed!", file=sys.stderr)
    report["tasks"]["dqi"] = {"config": asdict(dqi_cfg), "runs": dqi_runs}

    # 3. Benchmark III: dfthcsos (Gauge-Proximal Morphogenetic Co-Optimizer)
    print("\n=== [3/3] Building Benchmark III: dfthcsos (Synthetic FeMoCo Demo) ===", flush=True)
    chem_dir = stage / "dfthcsos"
    chem_res = run_synthetic_dfthcsos_demo(chem_dir)
    print(
        f"  {chem_res['status']} | L1 reduction={chem_res['l1_reduction_pct']:.2f}% | "
        f"err={chem_res['error_after_ha']:.5f} Ha | max_loader_Q={chem_res['max_loader_qubits']} <= 128 | "
        f"loaders={chem_res['n_loaders']} | sum_Toff={chem_res['sum_loader_toffolis']:,}",
        flush=True,
    )
    report["tasks"]["dfthcsos"] = chem_res

    # 4. Validate & package submission.zip
    print("\n=== [4/4] Validating & Packaging submission.zip ===", flush=True)
    manifest = package_submission_zip(stage, args.zip_out)
    print(
        f"Packaged {manifest['zip_path']} ({manifest['zip_bytes'] / (1024*1024):.2f} MB) | "
        f"sha256={manifest['zip_sha256'][:16]}...",
        flush=True,
    )
    report["manifest"] = manifest

    report_path = args.zip_out.with_suffix(".report.json")
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved verification report to {report_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
