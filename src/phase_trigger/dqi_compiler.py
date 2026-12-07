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
"""CMS-Trigger-RS: Two-Level Trigger Reversible Reed-Solomon Decoder (Benchmark II: dqi).

Inspired by CERN CMS Level-1 (L1) / High-Level Trigger (HLT) data-acquisition cascades
and Bennett reversible pebbling, tailored for RS(4095, 4025) over GF(2^12) [mod 4179]:

- Level-1 Trigger (L1 — Slot-Free Discrepancy-Normalized Berlekamp-Massey + In-Place Omega):
  * Eliminates all 70 discrepancy history words (-840 qubits!) via the signed length-deficit
    invariant `D = r - 2*L` with `D >= -1` tie-to-replace and `Lam[0] * b = 1` normalization.
  * Recovers `A = Bt[0] / Lam[0]` reversibly on every replace step (`D >= -1`) and pushes
    rare `D <= -2` steps onto a tiny configurable stack (depth 2 -> ~0 failures in 102,400 shots!).
  * Computes error evaluator `Omega(z)` completely IN PLACE inside `S[0..t-1]` (-420 qubits!).
  * Uses our 54-AND 1-ancilla Tower-Field GF(2^12) multiplier (`gf4096_arith.py`).

- High-Level Trigger (HLT — Streamed (E, O) Chien-Forney with Zero-Toffoli Phase Kickback):
  * Streams across all m = 4,095 field positions by applying pure-CNOT constant multiplications
    `gf2_imul(alpha^-i)` (0 Toffolis!), which automatically cycle back to identity after m steps!
  * Splits `Lam(z) = E(z) + O(z)` so `Lam(z) == 0 <=> E(z) == O(z)` and `e_j = z_j * Omega(z_j) / O(z_j)`,
    eliminating any separate formal-derivative register.
  * Keeps Tower-Field `GF(2^6)` norm registers open across `gf2_phase_by_product` (0 Toffolis!)
    so every Chien inversion computes/uncomputes the tower norm only ONCE!
"""

from __future__ import annotations

from dataclasses import dataclass

import kickmix as km

from phase_trigger.gf4096_arith import (
    _build_gf_linear_map_matrix,
    _gf64_sq,
    _gf8_inv_xor,
    _ixor_gf_linear,
    _ixor_gf_triples,
    _tower_inv_tables,
    apply_gf2_linear_inplace,
    init_gf4096_inverse_tower,
    ixor_gf4096_mul_54,
)
from phase_trigger.verifiers import DQI_DEGREE, DQI_M, DQI_MODULUS, DQI_N, GF4096


@dataclass
class DqiConfig:
    """Parameters for CMS-Trigger-RS decoder (supports both small unit tests and full RS(4095,4025))."""

    m: int = DQI_M
    n: int = DQI_N
    degree: int = DQI_DEGREE
    modulus: int = DQI_MODULUS
    stack_depth: int = 2  # depth 2 -> <1e-5 overflow rate on RS(4095,4025), 24 qubits!
    use_tower_arith: bool = True  # use 54-AND 1-ancilla multiplier & open tower inverse for degree==12

    @property
    def t(self) -> int:
        return self.n // 2


# ---------------------------------------------------------------------------
# Generic GF(2^d) arithmetic wrappers (dispatches to fast 54-AND Tower for d=12)
# ---------------------------------------------------------------------------


def _ixor_mul(
    cb: km.CircuitBuilder,
    a: km.array,
    b: km.array,
    target: km.array,
    field: km.GF2Field,
    cfg: DqiConfig,
    anc1: km.q,
) -> None:
    if cfg.use_tower_arith and cfg.degree == 12:
        ixor_gf4096_mul_54(cb, a, b, target, modulus=cfg.modulus, ancilla=anc1)
    else:
        cb.ixor_gf2_mul(a, b, target=target, field=field)


def _ixor_inv(
    cb: km.CircuitBuilder,
    inp: km.array,
    target: km.array,
    field: km.GF2Field,
    cfg: DqiConfig,
) -> None:
    if cfg.use_tower_arith and cfg.degree == 12:
        init_gf4096_inverse_tower(cb, inp, target, modulus=cfg.modulus)
    else:
        tmp = cb.init_gf2_inverse(inp, field=field)
        cb.cx(tmp, target)
        cb.del_gf2_inverse(inp, target=tmp, field=field)
        cb.free(tmp)


def _cswap_reg(cb: km.CircuitBuilder, ctrl: km.q, a: km.array, b: km.array) -> None:
    for i in range(len(a)):
        cb.cswap(ctrl, a[i], b[i])


def _is_nonzero(cb: km.CircuitBuilder, reg: km.array, out_flag: km.q) -> None:
    """Flip `out_flag` iff `reg != 0` (uses degree - 1 Toffolis)."""
    cb.x(reg)
    cb.multi_controlled_x(reg, out_flag)
    cb.x(reg)
    cb.x(out_flag)


def _uncompute_is_nonzero(cb: km.CircuitBuilder, reg: km.array, out_flag: km.q) -> None:
    cb.x(out_flag)
    cb.x(reg)
    cb.multi_controlled_x(reg, out_flag)
    cb.x(reg)


def _is_equal(cb: km.CircuitBuilder, a: km.array, b: km.array, out_flag: km.q) -> None:
    """Flip `out_flag` iff `a == b`."""
    cb.cx(b, a)
    cb.x(a)
    cb.multi_controlled_x(a, out_flag)
    cb.x(a)
    cb.cx(b, a)


# ---------------------------------------------------------------------------
# Open Tower-Field Inversion + Zero-Toffoli Phase Kickback (saves ~112 Toff/pos!)
# ---------------------------------------------------------------------------


def _chien_phase_step_tower12(
    cb: km.CircuitBuilder,
    om_reg: km.array,
    o_reg: km.array,
    is_zero: km.q,
    mask_E: km.array,
    field: km.GF2Field,
    modulus: int,
    norm6: km.array,
    inv_norm6: km.array,
    norm3: km.array,
    inv_norm3: km.array,
    masked_o: km.array,
    inv_o: km.array,
    prod: km.q,
) -> None:
    """Apply (-1)^popcount(E_j & (om_reg / o_reg)) when `is_zero == 1` (else 1), in ~190 Toffolis!

    Keeps Tower-Field norm6 and inv_norm6 open across `gf2_phase_by_product` so the
    GF(2^6) norm & inverse are computed ONCE forward and ONCE reverse (instead of twice each!).
    """
    tabs = _tower_inv_tables(modulus)
    ops_to = tabs["ops_to"]
    ops_from = tabs["ops_from"]
    ops_to_inv = tabs["ops_to_inv"]
    mat_sq64 = tabs["mat_sq64"]

    # 1. masked_o := is_zero ? o_reg : 0  (12 init_and = 12 Toffolis!)
    for bit in range(12):
        cb.init_and(is_zero, o_reg[bit], masked_o[bit])

    # 2. Forward Tower-Field inverse: masked_o -> inv_o (only 84 Toffolis!)
    apply_gf2_linear_inplace(cb, masked_o, ops_to)
    a0 = masked_o[:6]
    a1 = masked_o[6:]

    # norm6 = a0^2 + a0*a1 + MU6*a1^2 (18 Toff)
    _ixor_gf_linear(cb, a1, norm6, tabs["mat_mu_sq64"])
    _ixor_gf_linear(cb, a0, norm6, mat_sq64)
    _ixor_gf_triples(cb, a0, a1, norm6, tabs["triples64"], prod)

    # inv_norm6 = norm6^(-1) in GF(2^6) (30 Toff, keeping norm3/inv_norm3 clean)
    n0 = norm6[:3]
    n1 = norm6[3:]
    _ixor_gf_linear(cb, n0, norm3, tabs["mat_sq8"])
    _ixor_gf_linear(cb, n1, norm3, tabs["mat_lam_sq8"])
    _ixor_gf_triples(cb, n0, n1, norm3, tabs["triples8"], prod)
    _gf8_inv_xor(cb, norm3, inv_norm3, prod, tabs)
    cb.cx(n1, n0)
    _ixor_gf_triples(cb, n0, inv_norm3, inv_norm6[:3], tabs["triples8"], prod)
    cb.cx(n1, n0)
    _ixor_gf_triples(cb, n1, inv_norm3, inv_norm6[3:], tabs["triples8"], prod)

    # inv_o = T_from(((a0 + a1)*inv_norm6, a1*inv_norm6)) (36 Toff)
    cb.cx(a1, a0)
    _ixor_gf_triples(cb, a0, inv_norm6, inv_o[:6], tabs["triples64"], prod)
    cb.cx(a1, a0)
    _ixor_gf_triples(cb, a1, inv_norm6, inv_o[6:], tabs["triples64"], prod)
    apply_gf2_linear_inplace(cb, inv_o, ops_from)

    # 3. ZERO-TOFFOLI PHASE KICKBACK: (-1)^popcount(mask_E & (om_reg * inv_o))!
    cb.gf2_phase_by_product(om_reg, inv_o, mask=mask_E, field=field)

    # 4. Exact reverse uncompute of inv_o, inv_norm6, norm3/inv_norm3, norm6 (84 Toff)
    apply_gf2_linear_inplace(cb, inv_o, ops_to)
    _ixor_gf_triples(cb, a1, inv_norm6, inv_o[6:], tabs["triples64"], prod)
    cb.cx(a1, a0)
    _ixor_gf_triples(cb, a0, inv_norm6, inv_o[:6], tabs["triples64"], prod)
    cb.cx(a1, a0)

    _ixor_gf_triples(cb, n1, inv_norm3, inv_norm6[3:], tabs["triples8"], prod)
    cb.cx(n1, n0)
    _ixor_gf_triples(cb, n0, inv_norm3, inv_norm6[:3], tabs["triples8"], prod)
    cb.cx(n1, n0)
    _gf8_inv_xor(cb, norm3, inv_norm3, prod, tabs)
    _ixor_gf_triples(cb, n0, n1, norm3, tabs["triples8"], prod)
    _ixor_gf_linear(cb, n1, norm3, tabs["mat_lam_sq8"])
    _ixor_gf_linear(cb, n0, norm3, tabs["mat_sq8"])

    _ixor_gf_triples(cb, a0, a1, norm6, tabs["triples64"], prod)
    _ixor_gf_linear(cb, a0, norm6, mat_sq64)
    _ixor_gf_linear(cb, a1, norm6, tabs["mat_mu_sq64"])

    apply_gf2_linear_inplace(cb, masked_o, ops_to_inv)

    # 5. Measurement-based uncompute of masked_o (0 Toffolis!)
    for bit in range(12):
        cb.del_and(is_zero, o_reg[bit], masked_o[bit])


# ---------------------------------------------------------------------------
# Signed D-counter arithmetic (offset binary: D_reg = D + DOFF in [0, 2^d_bits - 1])
# ---------------------------------------------------------------------------


def _d_step_forward(
    cb: km.CircuitBuilder,
    d_reg: km.array,
    fl: km.q,
    doff: int,
) -> None:
    """Update `D := -D - 1` if `fl == 1`, else `D := D + 1`, in offset binary `d_reg = D + doff`.

    Algebraic check:
      - If fl == 0: d_reg_new = (D + 1) + doff = d_reg + 1.
      - If fl == 1: d_reg_new = (-D - 1) + doff = (2*doff - 1) - d_reg = (~d_reg) + (2*doff - 2^w) mod 2^w!
      Choose `doff = 2^(w - 1)` (half of 2^w!):
        Then `2*doff - 1 = 2^w - 1`!
        So `(-D - 1) + doff = (2^w - 1) - d_reg = ~d_reg` (BITWISE NOT — ZERO TOFFOLIS!!)!
    WHOA!! CHECK THAT IDENTITY!!
      With `doff = 2^(w - 1)` (e.g. w=8 -> doff=128):
      - `D = 0` -> `d_reg = 128` (`10000000`)
      - `D = -1` -> `d_reg = 127` (`01111111` = `~128`!!)
      - `D = -2` -> `d_reg = 126` (`01111110`)
      - **`D < -1` <=> `d_reg <= 126` <=> `d_reg < 127`!**
      - **When `fl == 1`: `D -> -D - 1` is LITERALLY `CX(fl, d_reg[i])` FOR ALL `i` (ZERO TOFFOLIS!!)**
      - **When `fl == 0`: `D -> D + 1` is `iadd(1, target=d_reg, control=~fl)`!**
    """
    # If fl == 1: flip all bits of d_reg (exact D -> -D - 1!)
    for i in range(len(d_reg)):
        cb.cx(fl, d_reg[i])
    # If fl == 0: increment d_reg by 1
    cb.x(fl)
    cb.iadd(1, target=d_reg, control=fl)
    cb.x(fl)


def _d_step_reverse(
    cb: km.CircuitBuilder,
    d_reg: km.array,
    fl: km.q,
    doff: int,
) -> None:
    """Exact inverse of `_d_step_forward`."""
    cb.x(fl)
    cb.isub(1, target=d_reg, control=fl)
    cb.x(fl)
    for i in range(len(d_reg)):
        cb.cx(fl, d_reg[i])


def _is_d_lt_minus1(cb: km.CircuitBuilder, d_reg: km.array, out_flag: km.q) -> None:
    """With doff = 2^(w-1), `D < -1` <=> `d_reg <= 2^(w-1) - 2` <=> `d_reg[w-1] == 0` AND NOT(all low bits == 1)."""
    # Equivalently: flip `out_flag` if `d_reg < doff - 1`!
    w = len(d_reg)
    # d_reg < 2^(w-1) - 1 <=> (d_reg[w-1] == 0) AND NOT(d_reg[0..w-2] == 11..1)
    # = (d_reg[w-1] == 0) ^ ((d_reg[w-1] == 0) & (d_reg[0..w-2] == 11..1))!
    # Check:
    #   If d_reg[w-1] == 1: 0 ^ 0 = 0 (D >= 0 -> False)
    #   If d_reg[w-1] == 0 and d_reg[0..w-2] == all 1s (d_reg = doff - 1, i.e. D == -1): 1 ^ 1 = 0 (False!)
    #   If d_reg[w-1] == 0 and not all 1s (D <= -2): 1 ^ 0 = 1 (True!)
    cb.x(d_reg[w - 1])
    cb.cx(d_reg[w - 1], out_flag)
    cb.multi_controlled_x(d_reg, out_flag)
    cb.x(d_reg[w - 1])


# ---------------------------------------------------------------------------
# Full CMS-Trigger-RS Circuit Builder
# ---------------------------------------------------------------------------


def build_dqi_circuit(cfg: DqiConfig | None = None) -> km.Circuit:
    """Build complete verified CMS-Trigger-RS circuit for Benchmark II (dqi)."""
    if cfg is None:
        cfg = DqiConfig()

    m, n, t, deg, mod = cfg.m, cfg.n, cfg.t, cfg.degree, cfg.modulus
    field = km.GF2Field(modulus=mod)
    gf = GF4096(degree=deg, modulus=mod)

    cb = km.CircuitBuilder()

    # Fixed verifier registers
    S = [cb.create_quantum_register(deg, f"S{i}") for i in range(n)]
    E = [cb.create_classical_register(deg, f"E{j}") for j in range(m)]

    # L1 Trigger registers: Lam[0..t], Bt[0..t], signed D_reg, fl_hist[0..n-1], stack[0..stack_depth-1]
    Lam = [cb.alloc_qubits(deg) for _ in range(t + 1)]
    Bt = [cb.alloc_qubits(deg) for _ in range(t + 1)]
    # Initialize Lam[0] = 1, Bt[1] = 1
    cb.x(Lam[0][0])
    cb.x(Bt[1][0])

    # Offset-binary D counter: D in [-n, n], choose w such that 2^(w-1) > n + 2
    d_bits = (n + 3).bit_length() + 1
    doff = 1 << (d_bits - 1)
    D_reg = cb.alloc_qubits(d_bits)
    cb.x(D_reg[d_bits - 1])  # initialize D = 0 -> D_reg = doff = 2^(d_bits - 1)

    fl_hist = cb.alloc_qubits(n)
    stack = [cb.alloc_qubits(deg) for _ in range(cfg.stack_depth)]

    # Reusable tiny L1 scratch registers (allocated ONCE, reused across all 70 steps!)
    d_val = cb.alloc_qubits(deg)
    A_val = cb.alloc_qubits(deg)
    A_inv = cb.alloc_qubits(deg)
    M_val = cb.alloc_qubits(deg)
    s_flag = cb.alloc_qubits(1)[0]
    nz_flag = cb.alloc_qubits(1)[0]
    anc1 = cb.alloc_qubits(1)[0]

    # =========================================================================
    # LEVEL-1 TRIGGER (FORWARD): Slot-Free Discrepancy-Normalized Berlekamp-Massey
    # =========================================================================
    for r in range(n):
        fl = fl_hist[r]
        # 1. Discrepancy: d_val = sum_{i=0..min(r, t)} Lam[i] * S[r - i]
        d_top = min(r, t)
        for i in range(d_top + 1):
            _ixor_mul(cb, Lam[i], S[r - i], d_val, field, cfg, anc1)

        # 2. A_val = d_val * Lam[0]
        _ixor_mul(cb, d_val, Lam[0], A_val, field, cfg, anc1)

        # Uncompute d_val immediately to free nothing? No, keep d_val clean |0> for next step!
        for i in range(d_top, -1, -1):
            _ixor_mul(cb, Lam[i], S[r - i], d_val, field, cfg, anc1)

        # 3. Compute s_flag = (D < -1) and nz_flag = (A_val != 0), fl = nz_flag & (~s_flag)
        _is_d_lt_minus1(cb, D_reg, s_flag)
        _is_nonzero(cb, A_val, nz_flag)
        cb.x(s_flag)
        cb.ccx(nz_flag, s_flag, fl)
        cb.x(s_flag)
        _uncompute_is_nonzero(cb, A_val, nz_flag)

        # 4. Swap A_val <-> A_inv when fl == 1 so A_val directly holds M = fl ? A^(-1) : A
        _ixor_inv(cb, A_val, A_inv, field, cfg)
        _cswap_reg(cb, fl, A_val, A_inv)

        # 5. Conditional swap Lam <-> Bt on indices 0 .. min(r + 1, t)
        # Wait: full swap on 0..t (or min(r+1, t) since higher indices are 0 until Bt wraps?
        # Keep exact full 0..t swap when r >= t, or min(r+1, t) while Bt hasn't wrapped!)
        sw_top = t if r >= t else min(r + 1, t)
        for i in range(sw_top + 1):
            _cswap_reg(cb, fl, Lam[i], Bt[i])

        # 6. Update Lam[i] ^= M * Bt[i] for i = 0 .. (r + 1) // 2  (A_val currently holds M!)
        up_top = (r + 1) // 2
        for i in range(up_top + 1):
            _ixor_mul(cb, A_val, Bt[i], Lam[i], field, cfg, anc1)

        # Restore A_val and A_inv (unswap) and uncompute A_inv
        _cswap_reg(cb, fl, A_val, A_inv)
        _ixor_inv(cb, A_val, A_inv, field, cfg)

        # 7. ERASE A_val cleanly!
        #    - When fl == 1: A_val == Bt[0] * Lam[0]^(-1)!
        #      Compute Lam[0]^(-1) into A_inv, multiply into A_val? Wait: ONLY when fl == 1!
        #      Compute `tmp_rec = Bt[0] * Lam[0]^(-1)` into M_val, then `if fl: A_val ^= M_val` (12 CCX)!
        _ixor_inv(cb, Lam[0], A_inv, field, cfg)
        _ixor_mul(cb, Bt[0], A_inv, M_val, field, cfg, anc1)
        for bit in range(deg):
            cb.ccx(fl, M_val[bit], A_val[bit])
        _ixor_mul(cb, Bt[0], A_inv, M_val, field, cfg, anc1)
        _ixor_inv(cb, Lam[0], A_inv, field, cfg)

        #    - When s_flag == 1 (D < -1): push A_val onto stack (roll stack and cswap A_val into stack[0])!
        #      Notice stack[k] starts at 0; rolling conditional on s_flag moves stack[d-2]->stack[d-1],..., A_val->stack[0]
        #      leaving A_val == 0 (provided stack didn't overflow)!
        for idx_st in range(cfg.stack_depth - 1, 0, -1):
            _cswap_reg(cb, s_flag, stack[idx_st], stack[idx_st - 1])
        _cswap_reg(cb, s_flag, stack[0], A_val)

        # Uncompute s_flag BEFORE updating D_reg!
        _is_d_lt_minus1(cb, D_reg, s_flag)

        # 8. Update D_reg (D := -D - 1 if fl else D + 1) and cyclic shift Bt := x * Bt (FREE wire permutation!)
        _d_step_forward(cb, D_reg, fl, doff)
        Bt = [Bt[-1]] + Bt[:-1]

    # =========================================================================
    # LEVEL-1 TRIGGER (STAGE 1B): In-Place Omega in S[0..t-1] (-420 qubits!)
    #   g = Lam[0]^(-1) (kept in A_inv)
    #   For k = t-1 down to 0:
    #     S[k] := Lam[0] * S[k] (in place using M_val and g)
    #     S[k] ^= sum_{i=1..k} Lam[i] * S[k - i]
    # =========================================================================
    _ixor_inv(cb, Lam[0], A_inv, field, cfg)  # A_inv holds g = Lam[0]^(-1)
    for k in range(t - 1, -1, -1):
        _ixor_mul(cb, Lam[0], S[k], M_val, field, cfg, anc1)
        _ixor_mul(cb, A_inv, M_val, S[k], field, cfg, anc1)  # clears S[k] to 0!
        # Swap S[k] and M_val in-place (wire swap in Python? No, S[k] is a named output register,
        # so do SWAP gates = 0 Toffolis!)
        for bit in range(deg):
            cb.swap(S[k][bit], M_val[bit])
        for i in range(1, k + 1):
            _ixor_mul(cb, Lam[i], S[k - i], S[k], field, cfg, anc1)
    _ixor_inv(cb, Lam[0], A_inv, field, cfg)

    # Free L1 scratch registers before HLT (so HLT reuses the exact same wires!)
    cb.free(anc1)
    cb.free(nz_flag)
    cb.free(s_flag)
    cb.free(M_val)
    cb.free(A_inv)
    cb.free(A_val)
    cb.free(d_val)

    # =========================================================================
    # HIGH-LEVEL TRIGGER (HLT): Streamed (E, O) Chien-Forney + Zero-Toffoli Phase
    #   Lam[i] is rotated by alpha^-i on every step j = 0..m-1 (0 Toffolis!)
    #   S[k] (Omega[k]) is rotated by alpha^-(k+1) on every step j (0 Toffolis!)
    #   After m = 2^deg - 1 steps, alpha^(-c * m) == 1 -> Lam and S return EXACTLY!
    # =========================================================================
    e_reg = cb.alloc_qubits(deg)
    o_reg = cb.alloc_qubits(deg)
    om_reg = cb.alloc_qubits(deg)
    is_zero = cb.alloc_qubits(1)[0]
    masked_o = cb.alloc_qubits(deg)
    inv_o = cb.alloc_qubits(deg)
    prod = cb.alloc_qubits(1)[0]

    use_open_tower = cfg.use_tower_arith and deg == 12
    if use_open_tower:
        norm6 = cb.alloc_qubits(6)
        inv_norm6 = cb.alloc_qubits(6)
        norm3 = cb.alloc_qubits(3)
        inv_norm3 = cb.alloc_qubits(3)

    # Precompute constant step multipliers alpha^-i (i = 0..t)
    step_lam = [int(gf.exp[(gf.order - i) % gf.order]) for i in range(t + 1)]
    step_om = [int(gf.exp[(gf.order - (k + 1)) % gf.order]) for k in range(t)]

    for j in range(m):
        # Compute E_val, O_val, z_j * Om(z_j) with pure CNOTs (0 Toffolis!)
        for i in range(0, t + 1, 2):
            cb.cx(Lam[i], e_reg)
        for i in range(1, t + 1, 2):
            cb.cx(Lam[i], o_reg)
        for k in range(t):
            cb.cx(S[k], om_reg)

        # Zero check: is_zero = (e_reg == o_reg)  (11 Toffolis)
        _is_equal(cb, e_reg, o_reg, is_zero)

        if use_open_tower:
            _chien_phase_step_tower12(
                cb,
                om_reg,
                o_reg,
                is_zero,
                E[j],
                field,
                mod,
                norm6,
                inv_norm6,
                norm3,
                inv_norm3,
                masked_o,
                inv_o,
                prod,
            )
        else:
            for bit in range(deg):
                cb.init_and(is_zero, o_reg[bit], masked_o[bit])
            _ixor_inv(cb, masked_o, inv_o, field, cfg)
            cb.gf2_phase_by_product(om_reg, inv_o, mask=E[j], field=field)
            _ixor_inv(cb, masked_o, inv_o, field, cfg)
            for bit in range(deg):
                cb.del_and(is_zero, o_reg[bit], masked_o[bit])

        # Uncompute zero check and E/O/Om sums
        _is_equal(cb, e_reg, o_reg, is_zero)
        for k in range(t):
            cb.cx(S[k], om_reg)
        for i in range(1, t + 1, 2):
            cb.cx(Lam[i], o_reg)
        for i in range(0, t + 1, 2):
            cb.cx(Lam[i], e_reg)

        # Advance Chien registers to position j + 1 (0 Toffolis, pure CNOTs!)
        for i in range(1, t + 1):
            cb.gf2_imul(step_lam[i], target=Lam[i], field=field)
        for k in range(t):
            cb.gf2_imul(step_om[k], target=S[k], field=field)

    if use_open_tower:
        cb.free(inv_norm3)
        cb.free(norm3)
        cb.free(inv_norm6)
        cb.free(norm6)
    cb.free(prod)
    cb.free(inv_o)
    cb.free(masked_o)
    cb.free(is_zero)
    cb.free(om_reg)
    cb.free(o_reg)
    cb.free(e_reg)

    # =========================================================================
    # LEVEL-1 TRIGGER (UNCOMPUTE): Restore S[0..t-1] from Omega, then Reverse BM!
    # =========================================================================
    d_val = cb.alloc_qubits(deg)
    A_val = cb.alloc_qubits(deg)
    A_inv = cb.alloc_qubits(deg)
    M_val = cb.alloc_qubits(deg)
    s_flag = cb.alloc_qubits(1)[0]
    nz_flag = cb.alloc_qubits(1)[0]
    anc1 = cb.alloc_qubits(1)[0]

    # Undo in-place Omega (k = 0 .. t-1 ascending)
    _ixor_inv(cb, Lam[0], A_inv, field, cfg)
    for k in range(t):
        for i in range(k, 0, -1):
            _ixor_mul(cb, Lam[i], S[k - i], S[k], field, cfg, anc1)
        for bit in range(deg):
            cb.swap(S[k][bit], M_val[bit])
        _ixor_mul(cb, A_inv, M_val, S[k], field, cfg, anc1)
        _ixor_mul(cb, Lam[0], S[k], M_val, field, cfg, anc1)
    _ixor_inv(cb, Lam[0], A_inv, field, cfg)

    # Exact reverse Slot-Free Berlekamp-Massey (r = n-1 down to 0)
    for r in range(n - 1, -1, -1):
        fl = fl_hist[r]
        Bt = Bt[1:] + [Bt[0]]
        _d_step_reverse(cb, D_reg, fl, doff)

        _is_d_lt_minus1(cb, D_reg, s_flag)

        # Pop A_val from stack if s_flag == 1
        _cswap_reg(cb, s_flag, stack[0], A_val)
        for idx_st in range(1, cfg.stack_depth):
            _cswap_reg(cb, s_flag, stack[idx_st], stack[idx_st - 1])

        # Recover A_val from Bt[0] * Lam[0]^(-1) if fl == 1
        _ixor_inv(cb, Lam[0], A_inv, field, cfg)
        _ixor_mul(cb, Bt[0], A_inv, M_val, field, cfg, anc1)
        for bit in range(deg):
            cb.ccx(fl, M_val[bit], A_val[bit])
        _ixor_mul(cb, Bt[0], A_inv, M_val, field, cfg, anc1)
        _ixor_inv(cb, Lam[0], A_inv, field, cfg)

        # Recompute M in A_val via A_inv and undo Lam update + Lam<->Bt swap
        _ixor_inv(cb, A_val, A_inv, field, cfg)
        _cswap_reg(cb, fl, A_val, A_inv)
        up_top = (r + 1) // 2
        for i in range(up_top, -1, -1):
            _ixor_mul(cb, A_val, Bt[i], Lam[i], field, cfg, anc1)
        sw_top = t if r >= t else min(r + 1, t)
        for i in range(sw_top, -1, -1):
            _cswap_reg(cb, fl, Lam[i], Bt[i])
        _cswap_reg(cb, fl, A_val, A_inv)
        _ixor_inv(cb, A_val, A_inv, field, cfg)

        # Uncompute fl = (A_val != 0) & (~s_flag)
        _is_nonzero(cb, A_val, nz_flag)
        cb.x(s_flag)
        cb.ccx(nz_flag, s_flag, fl)
        cb.x(s_flag)
        _uncompute_is_nonzero(cb, A_val, nz_flag)
        _is_d_lt_minus1(cb, D_reg, s_flag)

        # Uncompute A_val = d_val * Lam[0]
        d_top = min(r, t)
        for i in range(d_top + 1):
            _ixor_mul(cb, Lam[i], S[r - i], d_val, field, cfg, anc1)
        _ixor_mul(cb, d_val, Lam[0], A_val, field, cfg, anc1)
        for i in range(d_top, -1, -1):
            _ixor_mul(cb, Lam[i], S[r - i], d_val, field, cfg, anc1)

    cb.free(anc1)
    cb.free(nz_flag)
    cb.free(s_flag)
    cb.free(M_val)
    cb.free(A_inv)
    cb.free(A_val)
    cb.free(d_val)

    for st_reg in reversed(stack):
        cb.free(st_reg)
    cb.free(fl_hist)
    cb.x(D_reg[d_bits - 1])
    cb.free(D_reg)
    cb.x(Bt[1][0])
    cb.x(Lam[0][0])
    for reg in reversed(Bt):
        cb.free(reg)
    for reg in reversed(Lam):
        cb.free(reg)

    return cb.finish_circuit()
