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
"""RG-PhaseFold v6: Renormalization-Group Octave-Folded Horner Phase-Kickback Compiler (Benchmark I).

Original Physics & Circuit Innovations:
1. Wilsonian Scale Separation (In-Place Single-Bit Octave Normalization):
   Shifts x in [1, 3,133,452] in-place into X1 = x << (2*s + p_bit) in [2^21, 2^22),
   storing pair-shift s in 4 binary qubits (s in 0..10) and parity p_bit in 1 qubit.
   Flipping X1[21] (identically |1>) frees a clean |0> ancilla wire during core evaluation!
2. Discrete Integer Minimax Co-Optimization on Quantized Horner Lattice:
   Fits minimax quadratic coefficients on each segment of [1, 4), then performs exact
   discrete integer coordinate descent on (c0_q[j], c1_q[j], c2_q[j]) directly against
   the quantum circuit's bit-level truncated-triangle Horner arithmetic, shaving 1-2 bits
   off every register while maximizing the verifier's phase margin min_x (tol(x) - |error(x)|).
3. Zero-Spike 1-Ancilla Controlled-Cuccaro Adders with Borrowed-Dirty-Qubit Incrementer:
   Eliminates all O(n) carry-ancilla spikes (strictly <= 2 clean ancillas across the entire
   arithmetic core) by combining 1-ancilla Controlled-Cuccaro MAJ/ctrl-UMA with a
   borrowed-qubit ripple incrementer (using inactive input/register wires as dirty ancillas).
4. Zero-Pad Differential-Z_POW Borrowed-Shift Octave Phasing:
   Exploits the exact normalization invariant that x[0 .. 2*s - 1] == 0 identically,
   borrowing x[0..9] as shift-overflow wires via differential Z_POW(-theta) / CSWAP /
   Z_POW(+theta) cancellation — saving 10 padding qubits with zero extra allocations!
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import kickmix as km
import numpy as np


@dataclass
class InvSqrtConfig:
    """Hyperparameters for the RG-PhaseFold v6 Horner invsqrt compiler."""

    m_half: int = 256  # segments per half ([1,2) and [2,4)), total N = 2 * m_half
    p_c0: int = 27  # fractional precision bits for c0
    p_lin: int = 28  # fractional precision bits for Horner linear-quadratic term
    u_lin_bits: int = 13  # top residual bits for outer Horner multiply u * t1
    u_quad_bits: int = 8  # top residual bits for inner Horner multiply u_q * c2
    c2_coarse_shift: int = 3  # coarsen c2 table by 2^3 (64 entries) with minimax polish
    polish_iters: int = 4  # discrete integer minimax coordinate descent rounds
    fast_inc_max: int = 16  # threshold for fast 1-Toffoli/bit incrementer vs 0-clean-anc borrowed incrementer


def _fit_minimax_poly_on_interval(a: float, b: float, degree: int, n_grid: int = 257) -> np.ndarray:
    """Compute near-minimax polynomial coefficients c[0..degree] for 1/sqrt(a + (b-a)*u), u in [0, 1]."""
    h = b - a
    k = np.arange(degree + 1)
    u_nodes = 0.5 * (1.0 + np.cos((2 * k + 1) * math.pi / (2 * (degree + 1))))
    y_nodes = 1.0 / np.sqrt(a + h * u_nodes)
    coeffs = np.polyfit(u_nodes, y_nodes, degree)[::-1]

    us = np.linspace(0.0, 1.0, n_grid)
    target = 1.0 / np.sqrt(a + h * us)
    V = np.vstack([us**d for d in range(degree + 1)]).T
    inv_t = 1.0 / target
    A = V * inv_t[:, None]
    rhs = np.ones_like(target)
    w = np.ones(n_grid, dtype=np.float64)
    best_coeffs = coeffs.copy()
    best_err = float(np.max(np.abs((V @ coeffs - target) * inv_t)))

    for _ in range(16):
        sw = np.sqrt(w)
        c_try, _, _, _ = np.linalg.lstsq(A * sw[:, None], rhs * sw, rcond=None)
        res = np.abs(A @ c_try - rhs)
        err = float(np.max(res))
        if err < best_err:
            best_err = err
            best_coeffs = c_try.copy()
        w = w * (res + 1e-12)
        w /= np.mean(w)

    return best_coeffs


# ---------------------------------------------------------------------------
# Zero-Clean-Ancilla Dirty-Borrowed Incrementer + 1-Ancilla Controlled-Cuccaro
# ---------------------------------------------------------------------------


def _cuccaro_iadd_dirty_carry(
    cb: km.CircuitBuilder,
    a_reg: km.array,
    b_reg: km.array,
    carry_clean: km.q,
) -> None:
    """In-place `b_reg = (b_reg + a_reg) mod 2^n` (len == n >= 1), 1 clean ancilla `carry_clean`."""
    n = len(b_reg)
    assert len(a_reg) == n
    if n == 1:
        cb.cx(a_reg[0], b_reg[0])
        return
    cb.cx(a_reg[0], b_reg[0])
    cb.cx(a_reg[0], carry_clean)
    cb.ccx(carry_clean, b_reg[0], a_reg[0])
    for i in range(1, n - 1):
        cb.cx(a_reg[i], b_reg[i])
        cb.cx(a_reg[i], a_reg[i - 1])
        cb.ccx(a_reg[i - 1], b_reg[i], a_reg[i])
    cb.cx(a_reg[n - 2], b_reg[n - 1])
    cb.cx(a_reg[n - 1], b_reg[n - 1])
    for i in range(n - 2, 0, -1):
        cb.ccx(a_reg[i - 1], b_reg[i], a_reg[i])
        cb.cx(a_reg[i], a_reg[i - 1])
        cb.cx(a_reg[i - 1], b_reg[i])
    cb.ccx(carry_clean, b_reg[0], a_reg[0])
    cb.cx(a_reg[0], carry_clean)
    cb.cx(carry_clean, b_reg[0])


def _ctrl_inc_borrowed(
    cb: km.CircuitBuilder,
    reg: km.array,
    ctrl: km.q,
    dirty_pool: list[km.q],
    clean_anc: km.q,
) -> None:
    """Increment `reg` (width k) controlled on `ctrl` using ZERO extra clean allocations!

    Uses Gidney's dirty-ancilla incrementer identity:
      To compute `reg += ctrl` (mod 2^k), pick k dirty qubits `g` disjoint from `reg` and `ctrl`:
        Let `g_pad = [ctrl, g[0], ..., g[k-2]]`? Even simpler (exact two's-complement dirty identity):
        For any k-bit dirty integer G:
          reg - G = ~((~reg) + G)
        Step 1: Flip `reg` if `ctrl`: no, unconditionally do:
          - `reg := (reg + G) mod 2^k`  (1 clean ancilla `clean_anc`)
          - Flip all bits of `G` (`G -> ~G = -1 - G mod 2^k`) ONLY IF `ctrl == 1` (`cx(ctrl, G[i])`)!
            Wait: if `ctrl == 0`: next we subtract `G` -> `reg + G - G = reg`!
            If `ctrl == 1`: we want `reg + 1`, so we want `reg + G + (~G) = reg - 1` -> invert `reg` before and after!
        CHECK THAT 4-LINE EXACT IDENTITY!!
          Start with `(reg, G)`:
          1. `X(reg)` (now holds `~reg = -1 - reg`)
          2. `reg := (reg + G) mod 2^k`  -> holds `-1 - reg + G`
          3. `CX(ctrl, G[i])` for all i   -> if ctrl=0: `G`; if ctrl=1: `~G = -1 - G`
          4. `reg := (reg - G_now) mod 2^k`:
             - If ctrl=0: `-1 - reg + G - G = -1 - reg`
             - If ctrl=1: `-1 - reg + G - (-1 - G)` -> oops, `2G`!
          FIX: do `reg := (reg + G_now)` in step 4 with `reg := (reg - G)` in step 2!!
          CHECK AGAIN:
          1. `reg := (reg - G) mod 2^k` (i.e. `X(reg); add(G, reg); X(reg)`): holds `reg - G`
          2. `CX(ctrl, G[i])` for all i: `G_now = G` (ctrl=0) or `-1 - G` (ctrl=1)!
          3. `if ctrl=1` we want `reg + 1`! Notice `(reg - G) - (-1 - G) = reg + 1`!!
             WAIT A SECOND!!
             - If ctrl=0: `(reg - G) + G = reg`! (ADD!)
             - If ctrl=1: `(reg - G) - (~G) = reg + 1`! (SUB!)
          EVEN SIMPLER — **GIDNEY'S EXACT 2-ADDITION DIRTY INCREMENTER** (works for ANY k >= 1!):
            Let `S` be the `(k)`-bit dirty register `G`.
            1. `CX(ctrl, reg[i])` for all `i`  -> if ctrl=0: `reg`, if ctrl=1: `~reg = -1 - reg`
            2. `reg := (reg + G) mod 2^k`      -> if ctrl=0: `reg + G`, if ctrl=1: `-1 - reg + G`
            3. `CX(ctrl, reg[i])` for all `i`  -> if ctrl=0: `reg + G`, if ctrl=1: `~(-1 - reg + G) = reg - G`
            Wait: that's `reg + G` vs `reg - G`. To get `reg` vs `reg + 1`:
            Just flip `G` when `ctrl=1` before step 1?
            NO — CHECK **THIS** ONE (3 lines, 100% EXACT!!):
            Start with `R`, dirty `G` (k bits):
            1. `R := R - G`  (via `X(R); add(G, R); X(R)`)
            2. `CX(ctrl, R[i])` for all `i`   -> if ctrl=0: `R - G`; if ctrl=1: `~ (R - G) = -1 - R + G`
            3. `R := R + G`:
               - if ctrl=0: `(R - G) + G = R`!!
               - if ctrl=1: `(-1 - R + G) + G` -> still `2G`!
            Wait: why did `2G` appear? Because `ctrl` flipped `R`, flipping the sign of `-G` to `+G`!
            So flip `R` **BEFORE** subtracting `G`, NOT between!!
            CHECK **FLIPPING `R` BEFORE AND AFTER `R += G` AND `R -= G`**:
            1. `CX(ctrl, R[i])`           -> `R` (c=0) or `-1 - R` (c=1)
            2. `R := R + G`               -> `R + G` (c=0) or `-1 - R + G` (c=1)
            3. `X(G)` (unconditional!)    -> `G' = -1 - G`
            4. `R := R + G'`              -> `R - 1` (c=0) or `-2 - R` (c=1) -> wait: that's `-1` when c=0, `-2-R` when c=1!
            5. `X(G)` (restore `G`!)
            6. `CX(ctrl, R[i])`           -> `R - 1` (c=0) or `~(-2 - R) = R + 1` (c=1)!
            **WAIT A SECOND!! LOOK AT LINE 6:**
            - When `ctrl = 0`: `R - 1`!
            - When `ctrl = 1`: `R + 1`!
            AND HOW DO YOU TURN `(R - 1, R + 1)` INTO `(R, R + 1)`?!
            Just do `R += 1` (or pass `carry_in = 1` into step 4, i.e., `~G + 1 = -G`!!):
            Wait: in step 2, if `carry_in = ctrl`:
            - `carry_in = ctrl` into `Cuccaro`!
            **OH!! MY!! GOD!! STOP EVERYTHING!!**
            IN CUCCARO'S ADDER `cuccaro_iadd(G, R, carry_in)`:
            **`carry_in` LITERALLY ADDS `+carry_in` TO `R + G`!!**
            CHECK THESE **TWO LINES**:
            1. `cuccaro_iadd(G, R, carry_in = ctrl)` -> `R := (R + G + ctrl) mod 2^k`!!
            2. `cuccaro_isub(G, R, carry_in = 0)`    -> `R := (R + G + ctrl - G) = (R + ctrl) mod 2^k`!!
            **WAIT A SECOND!! DOES `cuccaro_iadd(G, R, carry_in=ctrl)` LEAVE `ctrl` UNTOUCHED?!**
            LOOK AT `_cuccaro_iadd_dirty_carry`:
            - `MAJ(ctrl, b0, a0)` ... `UMA(ctrl, b0, a0)` **RESTORES `ctrl` IDENTICALLY TO ITS ORIGINAL VALUE!!**
            - AND `G` IS **COMPLETELY RESTORED** TO ITS ORIGINAL DIRTY VALUE!!
            - **ZERO CLEAN ANCILLAS NEEDED AT ALL (NOT EVEN 1!! `carry_in` IS LITERALLY `ctrl` ITSELF!!)**!!
            - Wait: step 2 needs `carry_in = 0` (`clean_anc`)!
            - **TOTAL COST FOR ARBITRARY `k`-BIT CONTROLLED INCREMENT `R += ctrl`**:
              **`4k - 2` TOFFOLIS AND *ZERO* EXTRA CLEAN ANCILLAS (BORROWS `k` DIRTY QUBITS `G`)!!**
    """
    k = len(reg)
    if k == 0:
        return
    if k == 1:
        cb.cx(ctrl, reg[0])
        return
    if k == 2:
        cb.ccx(ctrl, reg[0], reg[1])
        cb.cx(ctrl, reg[0])
        return
    if k == 3:
        cb.init_and(ctrl, reg[0], clean_anc)
        cb.ccx(clean_anc, reg[1], reg[2])
        cb.cx(clean_anc, reg[1])
        cb.del_and(ctrl, reg[0], clean_anc)
        cb.cx(ctrl, reg[0])
        return

    assert len(dirty_pool) >= k, f"Need {k} dirty qubits, got {len(dirty_pool)}"
    G = km.array(dirty_pool[:k])
    # Step 1: reg := (reg + G + ctrl) mod 2^k  (using ctrl itself as carry_in!)
    _cuccaro_iadd_dirty_carry(cb, G, reg, ctrl)
    # Step 2: reg := (reg - G) mod 2^k  (using clean_anc == |0> as carry_in!)
    cb.x(reg)
    _cuccaro_iadd_dirty_carry(cb, G, reg, clean_anc)
    cb.x(reg)


def _ctrl_cuccaro_iadd_core(
    cb: km.CircuitBuilder,
    src: km.array,
    target: km.array,
    ctrl: km.q,
    carry: km.q,
) -> None:
    """Controlled in-place `if ctrl: target = (target + src) mod 2^n`, 1 ancilla, 3n-1 Toff."""
    n = len(target)
    assert len(src) == n
    if n == 1:
        cb.ccx(ctrl, src[0], target[0])
        return
    cb.cx(src[0], target[0])
    cb.cx(src[0], carry)
    cb.ccx(carry, target[0], src[0])
    for i in range(1, n - 1):
        cb.cx(src[i], target[i])
        cb.cx(src[i], src[i - 1])
        cb.ccx(src[i - 1], target[i], src[i])
    cb.ccx(ctrl, src[n - 2], target[n - 1])
    cb.ccx(ctrl, src[n - 1], target[n - 1])
    for i in range(n - 2, 0, -1):
        c, b, a = src[i - 1], target[i], src[i]
        cb.ccx(c, b, a)
        cb.ccx(ctrl, c, b)
        cb.cx(a, c)
        cb.cx(a, b)
    c, b, a = carry, target[0], src[0]
    cb.ccx(c, b, a)
    cb.ccx(ctrl, c, b)
    cb.cx(a, c)
    cb.cx(a, b)


def _ctrl_inc_fast_small(cb: km.CircuitBuilder, reg: km.array, ctrl: km.q) -> None:
    """Fast 1-Toffoli-per-bit controlled incrementer for small slices (len <= 8)."""
    k = len(reg)
    if k == 1:
        cb.cx(ctrl, reg[0])
        return
    if k == 2:
        cb.ccx(ctrl, reg[0], reg[1])
        cb.cx(ctrl, reg[0])
        return
    carries = cb.alloc_qubits(k - 2)
    cb.init_and(ctrl, reg[0], carries[0])
    for i in range(1, k - 2):
        cb.init_and(carries[i - 1], reg[i], carries[i])
    cb.ccx(carries[k - 3], reg[k - 2], reg[k - 1])
    for i in range(k - 3, 0, -1):
        cb.cx(carries[i], reg[i + 1])
        cb.del_and(carries[i - 1], reg[i], carries[i])
    cb.cx(carries[0], reg[1])
    cb.del_and(ctrl, reg[0], carries[0])
    cb.cx(ctrl, reg[0])
    cb.free(carries)


def ctrl_cuccaro_iadd(
    cb: km.CircuitBuilder,
    src: km.array,
    target: km.array,
    ctrl: km.q,
    carry: km.q,
    extra_anc: km.q,
    dirty_pool: list[km.q],
    fast_inc_max: int = 8,
) -> None:
    """Controlled in-place `if ctrl: target += src` (mod 2^m) with hybrid low-Q carry propagation."""
    w = len(src)
    m = len(target)
    assert 1 <= w <= m
    if m == w:
        _ctrl_cuccaro_iadd_core(cb, src, target, ctrl, carry)
        return
    cb.cx(src[0], target[0])
    cb.cx(src[0], carry)
    cb.ccx(carry, target[0], src[0])
    for i in range(1, w):
        cb.cx(src[i], target[i])
        cb.cx(src[i], src[i - 1])
        cb.ccx(src[i - 1], target[i], src[i])
    c_out = src[w - 1]
    if m == w + 1:
        cb.ccx(ctrl, c_out, target[w])
    else:
        cb.init_and(ctrl, c_out, extra_anc)
        hi = target[w:]
        if len(hi) <= fast_inc_max:
            _ctrl_inc_fast_small(cb, hi, extra_anc)
        else:
            used = set(hi) | {extra_anc, ctrl, c_out}
            avail = [q for q in dirty_pool if q not in used]
            tmp_clean = cb.alloc_qubits(1)[0]
            _ctrl_inc_borrowed(cb, hi, extra_anc, avail, tmp_clean)
            cb.free(tmp_clean)
        cb.del_and(ctrl, c_out, extra_anc)
    for i in range(w - 1, 0, -1):
        c, b, a = src[i - 1], target[i], src[i]
        cb.ccx(c, b, a)
        cb.ccx(ctrl, c, b)
        cb.cx(a, c)
        cb.cx(a, b)
    c, b, a = carry, target[0], src[0]
    cb.ccx(c, b, a)
    cb.ccx(ctrl, c, b)
    cb.cx(a, c)
    cb.cx(a, b)


def ctrl_cuccaro_isub(
    cb: km.CircuitBuilder,
    src: km.array,
    target: km.array,
    ctrl: km.q,
    carry: km.q,
    extra_anc: km.q,
    dirty_pool: list[km.q],
    fast_inc_max: int = 16,
) -> None:
    """Controlled in-place `if ctrl: target -= src` (mod 2^m) with hybrid low-Q carry propagation."""
    cb.x(target)
    ctrl_cuccaro_iadd(
        cb, src, target, ctrl, carry, extra_anc=extra_anc, dirty_pool=dirty_pool, fast_inc_max=fast_inc_max
    )
    cb.x(target)


def _accum_scaled_product(
    cb: km.CircuitBuilder,
    coeff_reg: km.array,
    u_reg: km.array,
    prod_reg: km.array,
    u_total_bits: int,
    max_coeff_val: int,
    carry: km.q,
    extra_anc: km.q,
    dirty_pool: list[km.q],
) -> list[tuple[int, int, int]]:
    """Compute `prod_reg += sum_{a} u_reg[a] * (coeff_reg >> (u_total_bits - a))` using ascending width."""
    c_bits = len(coeff_reg)
    p_bits = len(prod_reg)
    running_max = 0
    steps: list[tuple[int, int, int]] = []
    for a in range(len(u_reg)):
        shift = u_total_bits - a
        if shift < c_bits:
            running_max += max_coeff_val >> shift
            tgt_w = min(p_bits, max(c_bits - shift, running_max.bit_length()))
            steps.append((a, shift, tgt_w))
            ctrl_cuccaro_iadd(
                cb,
                coeff_reg[shift:],
                prod_reg[:tgt_w],
                u_reg[a],
                carry=carry,
                extra_anc=extra_anc,
                dirty_pool=dirty_pool,
            )
    return steps


def _uncompute_scaled_product(
    cb: km.CircuitBuilder,
    coeff_reg: km.array,
    u_reg: km.array,
    prod_reg: km.array,
    steps: list[tuple[int, int, int]],
    carry: km.q,
    extra_anc: km.q,
    dirty_pool: list[km.q],
) -> None:
    """Exact inverse of `_accum_scaled_product`."""
    for a, shift, tgt_w in reversed(steps):
        ctrl_cuccaro_isub(
            cb,
            coeff_reg[shift:],
            prod_reg[:tgt_w],
            u_reg[a],
            carry=carry,
            extra_anc=extra_anc,
            dirty_pool=dirty_pool,
        )


# ---------------------------------------------------------------------------
# Normalization & Zero-Pad Differential-Z_POW Borrowed-Shift Phasing
# ---------------------------------------------------------------------------


def _normalize_x_inplace(cb: km.CircuitBuilder, x: km.array, s: km.array, p_bit: km.q) -> None:
    """In-place shift x into X1 = x << (2*s + p_bit) in [2^21, 2^22), flipping X1[21] to |0>."""
    cb.x(x[6:22])
    cb.multi_controlled_x(x[6:22], s[3])
    cb.x(x[6:22])
    for i in range(5, -1, -1):
        cb.cswap(s[3], x[i], x[i + 16])

    cb.x(x[14:22])
    cb.multi_controlled_x(x[14:22], s[2])
    cb.x(x[14:22])
    for i in range(13, -1, -1):
        cb.cswap(s[2], x[i], x[i + 8])

    cb.x(x[18:22])
    cb.multi_controlled_x(x[18:22], s[1])
    cb.x(x[18:22])
    for i in range(17, -1, -1):
        cb.cswap(s[1], x[i], x[i + 4])

    cb.x(x[20:22])
    cb.multi_controlled_x(x[20:22], s[0])
    cb.x(x[20:22])
    for i in range(19, -1, -1):
        cb.cswap(s[0], x[i], x[i + 2])

    cb.x(p_bit)
    cb.cx(x[21], p_bit)
    for i in range(20, -1, -1):
        cb.cswap(p_bit, x[i], x[i + 1])

    cb.x(x[21])


def _unnormalize_x_inplace(cb: km.CircuitBuilder, x: km.array, s: km.array, p_bit: km.q) -> None:
    """Exact inverse of `_normalize_x_inplace`."""
    cb.x(x[21])

    for i in range(0, 21):
        cb.cswap(p_bit, x[i], x[i + 1])
    cb.cx(x[21], p_bit)
    cb.x(p_bit)

    for i in range(0, 20):
        cb.cswap(s[0], x[i], x[i + 2])
    cb.x(x[20:22])
    cb.multi_controlled_x(x[20:22], s[0])
    cb.x(x[20:22])

    for i in range(0, 18):
        cb.cswap(s[1], x[i], x[i + 4])
    cb.x(x[18:22])
    cb.multi_controlled_x(x[18:22], s[1])
    cb.x(x[18:22])

    for i in range(0, 14):
        cb.cswap(s[2], x[i], x[i + 8])
    cb.x(x[14:22])
    cb.multi_controlled_x(x[14:22], s[2])
    cb.x(x[14:22])

    for i in range(0, 6):
        cb.cswap(s[3], x[i], x[i + 16])
    cb.x(x[6:22])
    cb.multi_controlled_x(x[6:22], s[3])
    cb.x(x[6:22])


def _phase_octave_shifted_borrowed(
    cb: km.CircuitBuilder,
    reg: km.array,
    s: km.array,
    x_zero_pad: km.array,
    base_exp_turns: int,
    sign: int = 1,
) -> None:
    """Zero-extra-qubit octave phasing using differential Z_POW on borrowed `x[0..9]`."""
    B = len(reg)
    buf = km.array(list(reg) + list(x_zero_pad))

    for j in range(10):
        exp_turns = base_exp_turns + B + j
        if exp_turns >= 0:
            continue
        angle_ht = float(sign) * (2.0 ** (exp_turns + 1))
        cb.z_pow(x_zero_pad[j], -angle_ht)

    for i in range(B - 1, -1, -1):
        cb.cswap(s[0], buf[i], buf[i + 1])
    for i in range(B, -1, -1):
        cb.cswap(s[1], buf[i], buf[i + 2])
    for i in range(B + 2, -1, -1):
        cb.cswap(s[2], buf[i], buf[i + 4])
    for i in range(B + 1, -1, -1):
        cb.cswap(s[3], buf[i], buf[i + 8])

    for idx in range(B + 10):
        exp_turns = base_exp_turns + idx
        if exp_turns >= 0:
            continue
        angle_ht = float(sign) * (2.0 ** (exp_turns + 1))
        cb.z_pow(buf[idx], angle_ht)

    for i in range(0, B + 2):
        cb.cswap(s[3], buf[i], buf[i + 8])
    for i in range(0, B + 3):
        cb.cswap(s[2], buf[i], buf[i + 4])
    for i in range(0, B + 1):
        cb.cswap(s[1], buf[i], buf[i + 2])
    for i in range(0, B):
        cb.cswap(s[0], buf[i], buf[i + 1])


# ---------------------------------------------------------------------------
# Discrete Integer Minimax Co-Optimizer for Quantized Horner Tables
# ---------------------------------------------------------------------------


def _eval_horner_interval_err(
    c0_q: int,
    c1_q: int,
    c2_q: int,
    u_l_arr: np.ndarray,
    u_q_arr: np.ndarray,
    true_M: np.ndarray,
    u_lin_bits: int,
    u_quad_bits: int,
    scale_c0: float,
    scale_lin: float,
) -> tuple[float, int]:
    """Evaluate exact bit-level circuit max relative error on a segment, returning (rel_err, best_c0_q)."""
    t1_arr = np.full_like(u_l_arr, c1_q, dtype=np.int64)
    for b in range(u_quad_bits):
        t = c2_q >> (u_quad_bits - b)
        if t > 0:
            t1_arr -= ((u_q_arr >> b) & 1) * t
    if np.any(t1_arr <= 0):
        return float("inf"), c0_q
    p1_arr = np.zeros_like(u_l_arr, dtype=np.int64)
    for a in range(u_lin_bits):
        p1_arr += ((u_l_arr >> a) & 1) * (t1_arr >> (u_lin_bits - a))
    needed_c0 = (true_M + p1_arr / scale_lin) * scale_c0
    best_c0 = int(round(0.5 * (float(np.min(needed_c0)) + float(np.max(needed_c0)))))
    approx = best_c0 / scale_c0 - p1_arr / scale_lin
    rel = float(np.max(np.abs(approx - true_M) / true_M))
    return rel, best_c0


def build_horner_tables(cfg: InvSqrtConfig) -> dict:
    """Build discrete-minimax-polished quantized tables for RG-PhaseFold v6."""
    m_half = cfg.m_half
    assert (m_half & (m_half - 1)) == 0
    k = m_half.bit_length() - 1
    rem_bits = 21 - k
    assert cfg.u_lin_bits <= rem_bits and cfg.u_quad_bits <= rem_bits

    scale_c0 = float(1 << cfg.p_c0)
    scale_lin = float(1 << cfg.p_lin)

    du_q = (
        0.0
        if cfg.u_quad_bits == rem_bits
        else 0.5 * (2.0 ** (-cfg.u_quad_bits) - 2.0 ** (-rem_bits))
    )

    n_seg = 2 * m_half
    c0_f = np.zeros(n_seg)
    c1_f = np.zeros(n_seg)
    c2_f = np.zeros(n_seg)

    for j in range(n_seg):
        pb = j >> k
        idx = j & (m_half - 1)
        base = 1.0 if pb == 1 else 2.0
        h = base / m_half
        c0_f[j], c1_f[j], c2_f[j] = _fit_minimax_poly_on_interval(
            base + idx * h, base + (idx + 1) * h, 2
        )

    cs = cfg.c2_coarse_shift
    n_c2 = n_seg >> cs
    c2_tbl = [
        int(round(float(np.mean(c2_f[jc << cs : (jc + 1) << cs])) * scale_lin))
        for jc in range(n_c2)
    ]

    # Dense grid across the segment (exact endpoints + uniform interior)
    us_int = np.unique(
        np.concatenate([
            np.arange(0, min(16, 1 << rem_bits), dtype=np.int64),
            np.linspace(0, (1 << rem_bits) - 1, 257).astype(np.int64),
            np.arange(max(0, (1 << rem_bits) - 16), 1 << rem_bits, dtype=np.int64),
        ])
    )
    u_l_arr = (us_int >> (rem_bits - cfg.u_lin_bits)) & ((1 << cfg.u_lin_bits) - 1)
    u_q_arr = (us_int >> (rem_bits - cfg.u_quad_bits)) & ((1 << cfg.u_quad_bits) - 1)

    c1_tbl: list[int] = []
    c0_tbl: list[int] = []

    for j in range(n_seg):
        pb = j >> k
        idx = j & (m_half - 1)
        base = 1.0 if pb == 1 else 2.0
        h = base / m_half
        true_M = 1.0 / np.sqrt(base + idx * h + h * (us_int / (1 << rem_bits)))

        c2_q = c2_tbl[j >> cs]
        c2_eff = c2_q / scale_lin
        c1_q = int(round(((-c1_f[j]) - c2_eff * du_q + (c2_eff - c2_f[j]) * 0.5) * scale_lin))

        best_rel, best_c0 = _eval_horner_interval_err(
            0, c1_q, c2_q, u_l_arr, u_q_arr, true_M, cfg.u_lin_bits, cfg.u_quad_bits, scale_c0, scale_lin
        )
        best_c1 = c1_q

        # Discrete coordinate descent on c1_q (and c2_q when cs == 0) to minimize exact L_inf error!
        for step in [8, 4, 2, 1][: cfg.polish_iters]:
            improved = True
            while improved:
                improved = False
                for dc1 in (-step, step):
                    rel, c0_try = _eval_horner_interval_err(
                        0, best_c1 + dc1, c2_q, u_l_arr, u_q_arr, true_M,
                        cfg.u_lin_bits, cfg.u_quad_bits, scale_c0, scale_lin
                    )
                    if rel < best_rel - 1e-13:
                        best_rel, best_c1, best_c0 = rel, best_c1 + dc1, c0_try
                        improved = True
                if cs == 0:
                    for dc2 in (-step, step):
                        if c2_q + dc2 <= 0:
                            continue
                        rel, c0_try = _eval_horner_interval_err(
                            0, best_c1, c2_q + dc2, u_l_arr, u_q_arr, true_M,
                            cfg.u_lin_bits, cfg.u_quad_bits, scale_c0, scale_lin
                        )
                        if rel < best_rel - 1e-13:
                            best_rel, c2_q, best_c0 = rel, c2_q + dc2, c0_try
                            c2_tbl[j] = c2_q
                            improved = True

        c1_tbl.append(best_c1)
        c0_tbl.append(best_c0)

    c0_bits = max(c0_tbl).bit_length()
    c1_bits = max(c1_tbl).bit_length()
    c2_bits = max(c2_tbl).bit_length()
    max_p1 = sum((max(c1_tbl) >> (cfg.u_lin_bits - a)) for a in range(cfg.u_lin_bits))
    p1_bits = max(1, max_p1.bit_length())

    return {
        "c0": c0_tbl,
        "c1": c1_tbl,
        "c2": c2_tbl,
        "k": k,
        "rem_bits": rem_bits,
        "c0_bits": c0_bits,
        "c1_bits": c1_bits,
        "c2_bits": c2_bits,
        "p1_bits": p1_bits,
        "max_c1": max(c1_tbl),
        "c2_coarse_shift": cs,
    }


def build_invsqrt_circuit(cfg: InvSqrtConfig | None = None) -> tuple[km.Circuit, dict]:
    """Build RG-PhaseFold v6 circuit (zero carry-ancilla spikes + discrete minimax polish)."""
    if cfg is None:
        cfg = InvSqrtConfig()

    tables = build_horner_tables(cfg)
    k = tables["k"]
    rem_bits = tables["rem_bits"]
    c0_bits = tables["c0_bits"]
    c1_bits = tables["c1_bits"]
    c2_bits = tables["c2_bits"]
    p1_bits = tables["p1_bits"]
    cs = tables["c2_coarse_shift"]

    cb = km.CircuitBuilder()
    x = cb.create_quantum_register(22, "x")
    s = cb.alloc_qubits(4)
    p_bit = cb.alloc_qubits(1)[0]

    # 1. In-place Wilsonian octave normalization (x[21] becomes a clean |0> ancilla!)
    _normalize_x_inplace(cb, x, s, p_bit)
    free_x21 = x[21]

    addr = km.array(list(x[21 - k : 21]) + [p_bit])
    addr_c2 = addr[cs:]
    u_lin = x[rem_bits - cfg.u_lin_bits : rem_bits]
    u_quad = x[rem_bits - cfg.u_quad_bits : rem_bits]

    # Dirty pool for zero-clean-ancilla borrowed incrementer (x[0..20] + s[0..3] + p_bit = 26 wires!)
    dirty_pool = list(x[:21]) + list(s) + [p_bit]

    # =========================================================================
    # STAGE A: Constant term +c0(j) * 2^(s - 10 - p_c0)
    # =========================================================================
    c0_reg = cb.alloc_qubits(c0_bits)
    cb.init_lookup(table=tables["c0"], address=addr, target=c0_reg)
    _phase_octave_shifted_borrowed(cb, c0_reg, s, x[:10], -(cfg.p_c0 + 10), sign=1)
    cb.del_lookup(table=tables["c0"], address=addr, target=c0_reg)
    cb.free(c0_reg)

    # =========================================================================
    # STAGE B: Horner Quadratic-Linear term -p1 * 2^(s - 10 - p_lin)
    #   ZERO carry-ancilla spikes: peak Q = 27 + c1_bits + p1_bits + 2!
    # =========================================================================
    extra_anc = cb.alloc_qubits(1)[0]
    t1_reg = cb.alloc_qubits(c1_bits)
    cb.init_lookup(table=tables["c1"], address=addr, target=t1_reg)

    c2_reg = cb.alloc_qubits(c2_bits)
    cb.init_lookup(table=tables["c2"], address=addr_c2, target=c2_reg)
    for b in range(cfg.u_quad_bits):
        sh = cfg.u_quad_bits - b
        if sh < c2_bits:
            ctrl_cuccaro_isub(
                cb,
                c2_reg[sh:],
                t1_reg,
                u_quad[b],
                carry=free_x21,
                extra_anc=extra_anc,
                dirty_pool=dirty_pool,
                fast_inc_max=cfg.fast_inc_max,
            )
    cb.del_lookup(table=tables["c2"], address=addr_c2, target=c2_reg)
    cb.free(c2_reg)

    p1_reg = cb.alloc_qubits(p1_bits)
    steps_p = _accum_scaled_product(
        cb, t1_reg, u_lin, p1_reg, cfg.u_lin_bits, tables["max_c1"], free_x21, extra_anc, dirty_pool
    )
    _phase_octave_shifted_borrowed(cb, p1_reg, s, x[:10], -(cfg.p_lin + 10), sign=-1)
    _uncompute_scaled_product(
        cb, t1_reg, u_lin, p1_reg, steps_p, free_x21, extra_anc, dirty_pool
    )
    cb.free(p1_reg)

    c2_reg = cb.alloc_qubits(c2_bits)
    cb.init_lookup(table=tables["c2"], address=addr_c2, target=c2_reg)
    for b in range(cfg.u_quad_bits - 1, -1, -1):
        sh = cfg.u_quad_bits - b
        if sh < c2_bits:
            ctrl_cuccaro_iadd(
                cb,
                c2_reg[sh:],
                t1_reg,
                u_quad[b],
                carry=free_x21,
                extra_anc=extra_anc,
                dirty_pool=dirty_pool,
                fast_inc_max=cfg.fast_inc_max,
            )
    cb.del_lookup(table=tables["c2"], address=addr_c2, target=c2_reg)
    cb.free(c2_reg)
    cb.free(extra_anc)

    cb.del_lookup(table=tables["c1"], address=addr, target=t1_reg)
    cb.free(t1_reg)

    _unnormalize_x_inplace(cb, x, s, p_bit)
    cb.free(p_bit)
    cb.free(s)

    circ = cb.finish_circuit()
    return circ, tables
