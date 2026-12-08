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
"""Automated verification test suite for vqcc-phase-trigger."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

import kickmix as km
import numpy as np

from phase_trigger.dfthcsos_compiler import (
    build_morphogenetic_givens_tree,
    compile_angle_loader_qrom,
    optimize_weights_gauge_proximal,
    run_synthetic_dfthcsos_demo,
    verify_angle_loader_circuit,
)
from phase_trigger.dqi_compiler import DqiConfig, build_dqi_circuit
from phase_trigger.gf4096_arith import init_gf4096_inverse_tower, ixor_gf4096_mul_54
from phase_trigger.invsqrt_compiler import InvSqrtConfig, build_invsqrt_circuit
from phase_trigger.packaging import package_submission_zip, validate_submission_dir
from phase_trigger.verifiers import (
    GF4096,
    clopper_pearson_ucb,
    dfthcsos_lambda_eff,
    dqi_repetition_factor,
    verify_dqi,
    verify_invsqrt,
)


class TestGF4096Arithmetic(unittest.TestCase):
    def test_mul54_and_tower_inv(self) -> None:
        gf = GF4096()
        rng = np.random.default_rng(2026)

        cb = km.CircuitBuilder()
        a = cb.create_quantum_register(12, "a")
        b = cb.create_quantum_register(12, "b")
        t = cb.create_quantum_register(12, "t")
        ixor_gf4096_mul_54(cb, a, b, t)
        circ = cb.finish_circuit()
        self.assertEqual(circ.num_qubits, 37)  # 36 + 1 rolling ancilla
        self.assertEqual(circ.operation_statistics().num_toffoli_like, 54)

        sim = km.Simulator(64, seed=101)
        sim.use_same_registers_as(circ)
        av = rng.integers(0, 4096, size=64)
        bv = rng.integers(0, 4096, size=64)
        tv = rng.integers(0, 4096, size=64)
        for i in range(64):
            sim.write_within_shot("a", i, int(av[i]))
            sim.write_within_shot("b", i, int(bv[i]))
            sim.write_within_shot("t", i, int(tv[i]))
        sim.do(circ)
        for i in range(64):
            self.assertEqual(sim.read_within_shot("a", i, out=int), int(av[i]))
            self.assertEqual(sim.read_within_shot("b", i, out=int), int(bv[i]))
            self.assertEqual(
                sim.read_within_shot("t", i, out=int),
                int(tv[i]) ^ gf.mul(int(av[i]), int(bv[i])),
            )
            self.assertEqual(sim.read_shot_phase(i), 0)

        cb2 = km.CircuitBuilder()
        x = cb2.create_quantum_register(12, "x")
        y = cb2.create_quantum_register(12, "y")
        init_gf4096_inverse_tower(cb2, x, y)
        c2 = cb2.finish_circuit()
        sim2 = km.Simulator(64, seed=202)
        sim2.use_same_registers_as(c2)
        xv = np.concatenate([[0, 1, 2, 4095], rng.integers(0, 4096, size=60)])
        for i in range(64):
            sim2.write_within_shot("x", i, int(xv[i]))
        sim2.do(c2)
        for i in range(64):
            self.assertEqual(sim2.read_within_shot("x", i, out=int), int(xv[i]))
            self.assertEqual(sim2.read_within_shot("y", i, out=int), gf.inv(int(xv[i])))
            self.assertEqual(sim2.read_shot_phase(i), 0)


class TestInvSqrtBenchmark(unittest.TestCase):
    def test_invsqrt_default_passes_multi_salt(self) -> None:
        cfg = InvSqrtConfig()
        circ, _ = build_invsqrt_circuit(cfg)
        for salt in ("", "unit-test-salt"):
            res = verify_invsqrt(circ, shots_per_x=2, sample_stride=2500, batch_size=256, salt=salt)
            self.assertEqual(res.status, "PASS")
            self.assertEqual(res.failures, 0)
            self.assertGreater(res.ratio_vs_ref, 8.0)


class TestDqiBenchmark(unittest.TestCase):
    def test_dqi_small_rs15_exact(self) -> None:
        cfg = DqiConfig(m=15, n=6, degree=4, modulus=19, stack_depth=3, use_tower_arith=False)
        circ = build_dqi_circuit(cfg)
        res = verify_dqi(circ, num_shots=256, batch_size=64, m=15, n=6, degree=4, modulus=19)
        self.assertEqual(res.value_errors, 0)
        self.assertEqual(res.phase_errors, 0)

    def test_clopper_pearson_and_repetition(self) -> None:
        eps0 = clopper_pearson_ucb(0, 102_400)
        self.assertLess(eps0, 0.001)
        R0 = dqi_repetition_factor(eps0)
        self.assertAlmostEqual(R0, 1.19126, places=4)


class TestDfthcsosAndPackaging(unittest.TestCase):
    def test_morphogenetic_tree_and_gauge_prox(self) -> None:
        rng = np.random.default_rng(7)
        mat = np.abs(rng.normal(size=(8, 8)))
        mat = 0.5 * (mat + mat.T)
        edges = build_morphogenetic_givens_tree(mat)
        self.assertEqual(edges.shape, (7, 2))

        A = rng.normal(size=(32, 12))
        w0 = rng.normal(size=12)
        b = A @ w0
        prox = optimize_weights_gauge_proximal(A, b, w0, error_budget=0.019, max_iter=150)
        self.assertLessEqual(prox.error_after, 0.0191)
        self.assertLessEqual(prox.l1_norm_after, prox.l1_norm_before)

        self.assertTrue(np.isnan(dfthcsos_lambda_eff(49.0, 4.0)))
        self.assertTrue(np.isnan(dfthcsos_lambda_eff(55.0, 3.914898)))
        self.assertGreater(dfthcsos_lambda_eff(55.0, 4.0), 0.0)

    def test_qrom_loader_and_packaging_validation(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="vqcc_test_"))
        try:
            # Build valid dfthcsos demo
            chem_res = run_synthetic_dfthcsos_demo(tmp / "dfthcsos", n_orb=8, n_groups=4, n_angles_per_group=16, n_loaders=2)
            self.assertEqual(chem_res["status"], "PASS")
            self.assertLessEqual(chem_res["max_loader_qubits"], 128)

            # Stage dummy invsqrt + dqi for packaging validation tests
            cb = km.CircuitBuilder()
            q = cb.create_quantum_register(4, "x")
            cb.z(q[0])
            c_small = cb.finish_circuit()
            c_small.to_file(str(tmp / "invsqrt.kmb"), format="kmb")
            c_small.to_file(str(tmp / "dqi.kmb"), format="kmb")

            manifest = package_submission_zip(tmp, tmp / "sub.zip")
            self.assertTrue(manifest["valid"])
            self.assertTrue((tmp / "sub.zip").exists())

            # Negative check: create an angle index gap
            (tmp / "dfthcsos" / "angle_k_0.kmb").unlink()
            bad = validate_submission_dir(tmp)
            self.assertFalse(bad["valid"])
            self.assertTrue(any("contiguous" in e for e in bad["errors"]))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
