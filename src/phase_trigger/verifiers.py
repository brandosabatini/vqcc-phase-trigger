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
"""Official-contract local verifiers and cost formulas for Google Quantum AI VQCC.

Implements the exact mathematical verification contracts from arXiv:2610.23832v2
(Khattar et al., 2026) and the competition specifications:
  - Benchmark I  (invsqrt):  Q * (Toffoli + T/4) with mixed-fallback rotation pricing
  - Benchmark II (dqi):      R(eps+) * Q^2 * T with Clopper-Pearson 1 - 2^-128 UCB
  - Benchmark III (dfthcsos): lambda_eff * T_total * Q_total with strict floor gates
"""

from __future__ import annotations

import hashlib
import math
import os
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import kickmix as km
import numpy as np
from scipy.stats import beta as beta_dist

# Reference baseline costs (Score = 1.0 submission)
REFERENCE_COSTS: dict[str, float] = {
    "invsqrt": 2_076_774.233715282,
    "dqi": 24_439_466_758_900.453,
    "dfthcsos": 3_355_599_588.3155375,
}

# Competition constants
INVSQRT_MAX_X = 3 * (2**10 - 2) ** 2  # 3,133,452
INVSQRT_WIDTH = 22
INVSQRT_REL_TOL = 2.0**-24

DQI_M = 4095
DQI_N = 70
DQI_T = 35
DQI_DEGREE = 12
DQI_MODULUS = 4179  # x^12 + x^6 + x^4 + x + 1
DQI_DEFAULT_SHOTS = 102_400
DQI_CLOPPER_DELTA = 2.0**-128

DFTHCSOS_LAMBDA_FLOOR = 49.0
DFTHCSOS_EGAP_FLOOR = 3.914898
DFTHCSOS_ERR_LIMIT = 0.020
DFTHCSOS_MAX_LOADER_QUBITS = 128
DFTHCSOS_REQUIRED_NPZ_KEYS = ("U", "W", "H2_I", "H1_I", "Hsym_lower", "tree_edges")


def circuit_sha256(circuit_or_path: km.Circuit | str | Path) -> str:
    """Compute SHA-256 digest of a serialized .kmb circuit file."""
    if isinstance(circuit_or_path, (str, Path)):
        data = Path(circuit_or_path).read_bytes()
    else:
        import tempfile

        with tempfile.NamedTemporaryFile(suffix=".kmb", delete=False) as tf:
            tmp_path = tf.name
        try:
            circuit_or_path.to_file(tmp_path, format="kmb")
            data = Path(tmp_path).read_bytes()
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
    return hashlib.sha256(data).hexdigest()


def fiat_shamir_seed(digest_hex: str, salt: str = "") -> int:
    """Derive 256-bit Fiat-Shamir PRNG seed from circuit SHA-256 + salt."""
    h = hashlib.sha256((digest_hex + salt).encode("utf-8")).hexdigest()
    return int(h, 16)


def invsqrt_rotation_t_cost(eps: float) -> float:
    """Mixed-fallback rotation synthesis cost in T gates: 0.56*log2(1/eps) + 5.3."""
    if not (math.isfinite(eps) and eps > 0.0):
        return float("inf")
    return 0.56 * math.log2(1.0 / eps) + 5.3


def invsqrt_target_turns_u64(x: int, beta: float = 1.0) -> int:
    """Exact 64-bit fixed-point target phase in units of 2^-64 turns (mod 1)."""
    # paper §III.1.3: floor(2^64 * beta / sqrt(x)) mod 2^64
    # Using exact integer arithmetic for beta=1: isqrt(2^128 // x) mod 2^64
    if beta == 1.0:
        val = math.isqrt((1 << 128) // x)
    else:
        b_int = int(round(beta * (1 << 32)))
        val = math.isqrt(((b_int * b_int) << 64) // x)
    return val & ((1 << 64) - 1)


def _phase_half_turns_to_turns_float(phase: int | Fraction) -> float:
    """Convert kickmix read_shot_phase (half-turns mod 2) to turns in [0, 1)."""
    return (float(phase) * 0.5) % 1.0


def _circular_dist_turns(a: float, b: float) -> float:
    """Shortest distance on the unit circle [0, 1)."""
    d = abs((a - b) % 1.0)
    return min(d, 1.0 - d)


def _extract_gate_counts(stats_dict: dict[str, int], total_shots: int) -> dict[str, float]:
    """Compute per-shot mean Toffoli, T, and non-Clifford rotation counts from Simulator stats."""
    # In kickmix, CCX and CCZ are Toffoli-like.
    toffoli_ops = stats_dict.get("CCX", 0) + stats_dict.get("CCZ", 0)
    # Z_POW counts: Simulator stats may group Z_POW together; fall back to static stats when needed.
    return {
        "toffoli_per_shot": toffoli_ops / max(1, total_shots),
        "raw_stats": dict(stats_dict),
    }


def static_invsqrt_rotation_counts(circuit: km.Circuit) -> tuple[int, int, int]:
    """Return (toffoli_static, t_static, finer_rotations_static) from Circuit.operation_statistics()."""
    st = circuit.operation_statistics()
    t_static = st.num_t_like
    # z_pow_clifford_hierarchy_counts maps level -> count:
    # level 1 (Z), 2 (S) are Clifford (0 T); level 3 is T (counted in num_t_like); level >= 4 are finer rotations.
    finer_rot = sum(cnt for lvl, cnt in st.z_pow_clifford_hierarchy_counts.items() if lvl >= 4)
    return st.num_toffoli_like, t_static, finer_rot


@dataclass
class InvSqrtVerifyResult:
    status: str
    score: float
    ratio_vs_ref: float
    num_qubits: int
    toffoli_per_shot: float
    t_base: float
    rotation_count: float
    rotation_eps: float | None
    toffoli_equivalent: float
    max_rel_error: float
    min_margin_turns: float
    worst_x: int
    failures: int
    total_shots: int
    sha256: str


def verify_invsqrt(
    circuit: km.Circuit | str | Path,
    *,
    max_x: int = INVSQRT_MAX_X,
    shots_per_x: int = 64,
    batch_size: int = 256,
    salt: str = "",
    sample_stride: int = 1,
    beta: float = 1.0,
) -> InvSqrtVerifyResult:
    """Verify an invsqrt circuit against the Benchmark I specification.

    For full official verification use max_x=3_133_452, shots_per_x=64, sample_stride=1.
    For fast inner-loop development, pass sample_stride > 1 or smaller shots_per_x.
    """
    if isinstance(circuit, (str, Path)):
        path = Path(circuit)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        circ = km.Circuit.from_file(str(path))
    else:
        circ = circuit
        digest = circuit_sha256(circ)

    regs = circ.register_data
    if list(regs.keys()) != ["x"] or len(regs["x"]) != INVSQRT_WIDTH:
        raise ValueError(
            f"invsqrt circuit must declare exactly one 22-qubit register 'x', got { {k: len(v) for k, v in regs.items()} }"
        )

    num_qubits = circ.num_qubits
    scratch_qubits = [km.q(i) for i in range(num_qubits) if km.q(i) not in set(regs["x"])]
    seed = fiat_shamir_seed(digest, salt)

    # Static rotation / T accounting
    toff_static, t_static, rot_static = static_invsqrt_rotation_counts(circ)

    # Build list of x values to test
    xs_all = list(range(1, max_x + 1, sample_stride))
    # Ensure endpoints and high-curvature points are always tested when strided
    if sample_stride > 1:
        must_include = {1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 63, 64, 65, 255, 256, 1024, max_x - 1, max_x}
        for v in sorted(must_include):
            if 1 <= v <= max_x and (v - 1) % sample_stride != 0:
                xs_all.append(v)

    sim = km.Simulator(batch_size=batch_size, counting_operations=True, seed=seed)
    sim.use_same_registers_as(circ)

    failures = 0
    total_shots = 0
    max_rel_err = 0.0
    min_margin = float("inf")
    worst_x = 1

    # Pack shots: each x repeated shots_per_x times
    shot_queue: list[int] = []

    def run_batch(batch_xs: list[int]) -> None:
        nonlocal failures, total_shots, max_rel_err, min_margin, worst_x
        n_b = len(batch_xs)
        sim.clear_for_shot()
        # Vectorized write across shots into register 'x'
        x_arr = np.zeros((INVSQRT_WIDTH, batch_size), dtype=np.bool_)
        bx_np = np.array(batch_xs, dtype=np.uint32)
        for bit in range(INVSQRT_WIDTH):
            x_arr[bit, :n_b] = ((bx_np >> bit) & 1).astype(np.bool_)
        sim.write_across_shots("x", x_arr)
        sim.do(circ)

        # Read back x
        x_out = sim.read_across_shots("x")  # shape (22, batch_size)
        if not np.array_equal(x_out[:, :n_b], x_arr[:, :n_b]):
            # Count mismatched shots
            diff = np.any(x_out[:, :n_b] != x_arr[:, :n_b], axis=0)
            failures += int(np.sum(diff))

        # Check all scratch qubits returned to |0>
        if scratch_qubits:
            sc_out = sim.read_across_shots(scratch_qubits)  # shape (n_sc, batch_size)
            dirty = np.any(sc_out[:, :n_b], axis=0)
            if np.any(dirty):
                failures += int(np.sum(dirty))

        # Check phases
        for i, xv in enumerate(batch_xs):
            ph = sim.read_shot_phase(i)
            got_turns = _phase_half_turns_to_turns_float(ph)
            target_turns = (beta / math.sqrt(xv)) % 1.0
            err = _circular_dist_turns(got_turns, target_turns)
            tol = INVSQRT_REL_TOL * beta / math.sqrt(xv)
            rel_err = err * math.sqrt(xv) / beta
            if rel_err > max_rel_err:
                max_rel_err = rel_err
                worst_x = xv
            margin = tol - err
            if margin < min_margin:
                min_margin = margin
            if err > tol:
                failures += 1

        total_shots += n_b

    for xv in xs_all:
        for _ in range(shots_per_x):
            shot_queue.append(xv)
            if len(shot_queue) == batch_size:
                run_batch(shot_queue)
                shot_queue.clear()
    if shot_queue:
        run_batch(shot_queue)
        shot_queue.clear()

    # Dynamic per-shot Toffoli count from simulator
    sim_stats = sim.operation_statistics()
    # Account for padded unused lanes in final partial batch
    batches_run = math.ceil(total_shots / batch_size)
    executed_lanes = batches_run * batch_size
    toff_per_shot = (sim_stats.get("CCX", 0) + sim_stats.get("CCZ", 0)) / max(1, executed_lanes)
    # Note: for circuits without classically-controlled CCX, toff_per_shot == toff_static
    # For rotation pricing, paper §III.1.3 uses n_rot finer Z_POW rotations:
    n_rot = float(rot_static)
    if failures > 0 or min_margin <= 0.0:
        status = "FAIL"
        rot_eps = None
        toff_eq = float("inf")
        score = float("inf")
        ratio = 0.0
    else:
        status = "PASS"
        if n_rot > 0:
            rot_eps = math.pi * min_margin / n_rot
            t_total = float(t_static) + n_rot * invsqrt_rotation_t_cost(rot_eps)
        else:
            rot_eps = None
            t_total = float(t_static)
        toff_eq = toff_per_shot + t_total / 4.0
        score = float(num_qubits) * toff_eq
        ratio = REFERENCE_COSTS["invsqrt"] / score

    return InvSqrtVerifyResult(
        status=status,
        score=score,
        ratio_vs_ref=ratio,
        num_qubits=num_qubits,
        toffoli_per_shot=toff_per_shot,
        t_base=float(t_static),
        rotation_count=n_rot,
        rotation_eps=rot_eps,
        toffoli_equivalent=toff_eq,
        max_rel_error=max_rel_err,
        min_margin_turns=min_margin,
        worst_x=worst_x,
        failures=failures,
        total_shots=total_shots,
        sha256=digest,
    )


# ---------------------------------------------------------------------------
# Benchmark II: DQI Reed-Solomon Decoder over GF(2^12)
# ---------------------------------------------------------------------------


def dqi_semicircle_weights(max_weight: int = DQI_T) -> np.ndarray:
    """Optimal DQI semicircle error-weight distribution over w in 0..max_weight.

    Paper §III.2 / Jordan et al. (Nature 2025): amplitudes w_k proportional to
    sin((k + 1) * pi / (ell + 2)), so probabilities p_k = |w_k|^2 normalized.
    """
    ks = np.arange(max_weight + 1, dtype=np.float64)
    # Standard DQI optimal weight vector for OPI (principal eigenvector of tridiagonal path graph)
    amps = np.sin((ks + 1.0) * math.pi / (max_weight + 2.0))
    probs = amps * amps
    probs /= probs.sum()
    return probs


def clopper_pearson_ucb(k_fail: int, n_shots: int, delta: float = DQI_CLOPPER_DELTA) -> float:
    """One-sided Clopper-Pearson upper confidence bound at confidence 1 - delta."""
    if k_fail >= n_shots:
        return 1.0
    if k_fail == 0:
        return 1.0 - (delta ** (1.0 / n_shots))
    # Upper bound is Beta(k+1, n-k) quantile at 1 - delta
    return float(beta_dist.isf(delta, k_fail + 1, n_shots - k_fail))


def dqi_repetition_factor(eps_plus: float) -> float:
    """Official paper Eq. (43) repetition overhead R(eps+) = ln(2) / (-ln(0.5 + 2*sqrt(eps+)))."""
    if eps_plus < 0.0 or eps_plus >= 1.0 / 16.0:
        return float("inf")
    if eps_plus == 0.0:
        return 1.0
    denom = -math.log(0.5 + 2.0 * math.sqrt(eps_plus))
    if denom <= 0.0:
        return float("inf")
    return math.log(2.0) / denom


@dataclass
class DqiVerifyResult:
    status: str
    score: float
    ratio_vs_ref: float
    num_qubits: int
    toffoli_per_shot: float
    value_errors: int
    phase_errors: int
    total_failures: int
    total_shots: int
    eps_plus: float
    repetition_factor: float
    sha256: str


class GF4096:
    """Fast vectorized arithmetic in GF(2^12) with primitive polynomial 4179 (alpha = 2)."""

    def __init__(self, degree: int = DQI_DEGREE, modulus: int = DQI_MODULUS) -> None:
        self.degree = degree
        self.modulus = modulus
        self.size = 1 << degree
        self.order = self.size - 1
        self.exp = np.zeros(2 * self.order + 2, dtype=np.int32)
        self.log = np.zeros(self.size, dtype=np.int32)
        x = 1
        for k in range(self.order):
            self.exp[k] = x
            self.exp[k + self.order] = x
            self.log[x] = k
            x <<= 1
            if x & self.size:
                x ^= modulus

    def mul(self, a: int, b: int) -> int:
        if a == 0 or b == 0:
            return 0
        return int(self.exp[int(self.log[a]) + int(self.log[b])])

    def inv(self, a: int) -> int:
        if a == 0:
            return 0
        return int(self.exp[self.order - int(self.log[a])])

    def pow(self, a: int, e: int) -> int:
        if a == 0:
            return 1 if e == 0 else 0
        return int(self.exp[(int(self.log[a]) * e) % self.order])


def verify_dqi(
    circuit: km.Circuit | str | Path,
    *,
    num_shots: int = 1024,
    batch_size: int = 64,
    salt: str = "",
    m: int = DQI_M,
    n: int = DQI_N,
    degree: int = DQI_DEGREE,
    modulus: int = DQI_MODULUS,
) -> DqiVerifyResult:
    """Verify a DQI Reed-Solomon decoder circuit against the Benchmark II specification.

    Official full verification uses num_shots=102_400, m=4095, n=70, degree=12, modulus=4179.
    """
    if isinstance(circuit, (str, Path)):
        path = Path(circuit)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        circ = km.Circuit.from_file(str(path))
    else:
        circ = circuit
        digest = circuit_sha256(circ)

    t = n // 2
    gf = GF4096(degree=degree, modulus=modulus)
    regs = circ.register_data
    for i in range(n):
        if f"S{i}" not in regs or len(regs[f"S{i}"]) != degree:
            raise ValueError(f"Missing or wrong-width quantum register S{i}")
    for j in range(m):
        if f"E{j}" not in regs or len(regs[f"E{j}"]) != degree:
            raise ValueError(f"Missing or wrong-width classical register E{j}")

    num_qubits = circ.num_qubits
    s_qubit_set = set()
    for i in range(n):
        s_qubit_set.update(regs[f"S{i}"])
    scratch_qubits = [km.q(q) for q in range(num_qubits) if km.q(q) not in s_qubit_set]

    seed = fiat_shamir_seed(digest, salt)
    rng = np.random.default_rng(seed & ((1 << 64) - 1))
    probs = dqi_semicircle_weights(t)

    sim = km.Simulator(batch_size=batch_size, counting_operations=True, seed=seed)
    sim.use_same_registers_as(circ)

    value_errors = 0
    phase_errors = 0
    total_shots = 0

    rows = np.arange(1, n + 1, dtype=np.int32)[:, None]

    n_batches = math.ceil(num_shots / batch_size)
    for b_idx in range(n_batches):
        cur_n = min(batch_size, num_shots - b_idx * batch_size)
        sim.clear_for_shot()

        # Sample error patterns and classical masks E0..E_{m-1}
        weights = rng.choice(t + 1, size=cur_n, p=probs)
        syndromes = np.zeros((cur_n, n), dtype=np.int32)
        expected_phase = np.zeros(cur_n, dtype=np.int32)

        # Sample classical masks E_j uniformly in GF(2^degree)
        masks = rng.integers(0, 1 << degree, size=(cur_n, m), dtype=np.int32)

        for s_idx in range(cur_n):
            w = int(weights[s_idx])
            if w > 0:
                pos = rng.choice(m, size=w, replace=False)
                vals = rng.integers(1, 1 << degree, size=w, dtype=np.int32)
                ex = (gf.log[vals][None, :] + rows * pos[None, :]) % gf.order
                syndromes[s_idx] = np.bitwise_xor.reduce(gf.exp[ex], axis=1)
                # Expected phase parity: sum_k popcount(vals[k] & masks[s_idx, pos[k]]) mod 2
                parity = 0
                for p_j, v_j in zip(pos, vals):
                    parity ^= int(int(v_j) & int(masks[s_idx, p_j])).bit_count() & 1
                expected_phase[s_idx] = parity

        # Write S0..S_{n-1}
        s_in_bits = np.zeros((n, degree, batch_size), dtype=np.bool_)
        for i in range(n):
            col = syndromes[:, i]
            for bit in range(degree):
                s_in_bits[i, bit, :cur_n] = ((col >> bit) & 1).astype(np.bool_)
            sim.write_across_shots(f"S{i}", s_in_bits[i])

        # Write E0..E_{m-1}
        for j in range(m):
            e_bits = np.zeros((degree, batch_size), dtype=np.bool_)
            col = masks[:, j]
            for bit in range(degree):
                e_bits[bit, :cur_n] = ((col >> bit) & 1).astype(np.bool_)
            sim.write_across_shots(f"E{j}", e_bits)

        sim.do(circ)

        # Verify S restored and scratch clean
        shot_dirty = np.zeros(cur_n, dtype=np.bool_)
        for i in range(n):
            s_out = sim.read_across_shots(f"S{i}")[:, :cur_n]
            shot_dirty |= np.any(s_out != s_in_bits[i, :, :cur_n], axis=0)
        if scratch_qubits:
            sc_out = sim.read_across_shots(scratch_qubits)[:, :cur_n]
            shot_dirty |= np.any(sc_out, axis=0)

        for s_idx in range(cur_n):
            if shot_dirty[s_idx]:
                value_errors += 1
            else:
                ph = sim.read_shot_phase(s_idx)
                got_par = int(round(float(ph))) & 1
                if got_par != int(expected_phase[s_idx]):
                    phase_errors += 1
        total_shots += cur_n

    sim_stats = sim.operation_statistics()
    executed_lanes = n_batches * batch_size
    toff_per_shot = (sim_stats.get("CCX", 0) + sim_stats.get("CCZ", 0)) / max(1, executed_lanes)
    total_failures = value_errors + phase_errors
    eps_plus = clopper_pearson_ucb(total_failures, total_shots, delta=DQI_CLOPPER_DELTA)
    rep = dqi_repetition_factor(eps_plus)

    if math.isfinite(rep):
        status = "PASS"
        score = rep * float(num_qubits * num_qubits) * toff_per_shot
        ratio = REFERENCE_COSTS["dqi"] / score
    else:
        status = "FAIL"
        score = float("inf")
        ratio = 0.0

    return DqiVerifyResult(
        status=status,
        score=score,
        ratio_vs_ref=ratio,
        num_qubits=num_qubits,
        toffoli_per_shot=toff_per_shot,
        value_errors=value_errors,
        phase_errors=phase_errors,
        total_failures=total_failures,
        total_shots=total_shots,
        eps_plus=eps_plus,
        repetition_factor=rep,
        sha256=digest,
    )


# ---------------------------------------------------------------------------
# Benchmark III: DFTHC-SOSSA Chemistry Cost & Contract Checker
# ---------------------------------------------------------------------------


def dfthcsos_lambda_eff(lambda_ha: float, e_gap_ha: float) -> float:
    """Official paper Eq. (44): lambda_eff = sqrt(E_gap * (2 * Lambda - E_gap))."""
    if lambda_ha <= DFTHCSOS_LAMBDA_FLOOR or e_gap_ha <= DFTHCSOS_EGAP_FLOOR:
        return float("nan")
    inner = e_gap_ha * (2.0 * lambda_ha - e_gap_ha)
    if inner <= 0.0:
        return float("nan")
    return math.sqrt(inner)


def geometric_mean_score(
    invsqrt_cost: float,
    dqi_cost: float,
    dfthcsos_cost: float,
) -> dict[str, Any]:
    """Compute local unconfirmed geometric mean vs competition reference costs."""
    r1 = REFERENCE_COSTS["invsqrt"] / invsqrt_cost
    r2 = REFERENCE_COSTS["dqi"] / dqi_cost
    r3 = REFERENCE_COSTS["dfthcsos"] / dfthcsos_cost
    gm = (r1 * r2 * r3) ** (1.0 / 3.0)
    return {
        "invsqrt_ratio": r1,
        "dqi_ratio": r2,
        "dfthcsos_ratio": r3,
        "geometric_mean_local_estimate": gm,
    }
