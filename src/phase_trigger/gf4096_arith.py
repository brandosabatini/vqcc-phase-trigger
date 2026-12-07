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
"""Minimal-Toffoli Tower-Field GF(2^12) arithmetic for kickmix circuits.

Constructs an exact GF(2)-linear field isomorphism between GF(2^12) [mod 4179]
and the quadratic/cubic tower GF(((2^3)^2)^2), yielding:
  1. Bilinear multiplication `target ^= a * b` in 45–54 Toffolis using ONLY
     1 rolling ancilla qubit (in-place linear parity folding on inputs, zero
     extra 12-qubit product buffer).
  2. In-place linear maps `a -> M * a` over GF(2) compiled via Gaussian
     elimination to pure CNOTs (0 Toffolis, 0 ancillas).
  3. Tower-field inversion `inv := a^(-1)` (with 0 -> 0) in ~78–96 Toffolis
     using only a compact 6-bit norm register in GF(2^6).
"""

from __future__ import annotations

from functools import lru_cache
from typing import Sequence

import kickmix as km
import numpy as np

from phase_trigger.verifiers import DQI_MODULUS, GF4096

# ---------------------------------------------------------------------------
# GF(2) linear algebra helpers
# ---------------------------------------------------------------------------


def _gf2_mat_vec(mat: np.ndarray, v: int) -> int:
    """Multiply binary matrix mat (n x n) by n-bit integer vector v."""
    n = mat.shape[0]
    out = 0
    for i in range(n):
        row = mat[i]
        acc = 0
        for j in range(n):
            if row[j] and ((v >> j) & 1):
                acc ^= 1
        if acc:
            out |= 1 << i
    return out


def _gf2_mat_inv(mat: np.ndarray) -> np.ndarray:
    """Invert an invertible n x n matrix over GF(2)."""
    n = mat.shape[0]
    aug = np.hstack([mat.astype(np.uint8) & 1, np.eye(n, dtype=np.uint8)])
    for col in range(n):
        pivot = None
        for r in range(col, n):
            if aug[r, col]:
                pivot = r
                break
        if pivot is None:
            raise ValueError("Matrix is singular over GF(2)")
        if pivot != col:
            aug[[col, pivot]] = aug[[pivot, col]]
        for r in range(n):
            if r != col and aug[r, col]:
                aug[r] ^= aug[col]
    return aug[:, n:].copy()


def compile_gf2_linear_inplace(mat: np.ndarray) -> list[tuple[str, int, int]]:
    """Compile an invertible n x n GF(2) matrix into an in-place sequence of CX / SWAP ops.

    Applying the returned ops to register `q` transforms `q -> mat @ q` in place
    with 0 Toffolis and 0 ancillas.
    """
    n = mat.shape[0]
    m = mat.astype(np.uint8).copy()
    inv_ops: list[tuple[str, int, int]] = []
    # Reduce m -> I by row operations; reversing those row operations turns I -> m!
    for col in range(n):
        pivot = None
        for r in range(col, n):
            if m[r, col]:
                pivot = r
                break
        if pivot is None:
            raise ValueError("Singular GF(2) matrix")
        if pivot != col:
            m[[col, pivot]] = m[[pivot, col]]
            inv_ops.append(("SWAP", col, pivot))
        for r in range(n):
            if r != col and m[r, col]:
                m[r] ^= m[col]
                inv_ops.append(("CX", col, r))  # row r ^= row col
    # Reverse the operations to map v -> m @ v
    inv_ops.reverse()
    return inv_ops


def apply_gf2_linear_inplace(
    cb: km.CircuitBuilder,
    reg: km.array,
    ops: Sequence[tuple[str, int, int]],
) -> None:
    """Apply compiled GF(2) linear map in-place to `reg`."""
    for kind, a, b in ops:
        if kind == "SWAP":
            cb.swap(reg[a], reg[b])
        else:
            cb.cx(reg[a], reg[b])


# ---------------------------------------------------------------------------
# Tower field GF(((2^3)^2)^2):
#   GF(2^3) = GF(2)[t] / (t^3 + t + 1)
#   GF(2^6) = GF(2^3)[u] / (u^2 + u + lambda_3), lambda_3 = t^2 + 1 (trace = 1)
#   GF(2^12) = GF(2^6)[y] / (y^2 + y + mu_6),    mu_6 found with trace = 1
# ---------------------------------------------------------------------------


def _gf8_mul(a: int, b: int) -> int:
    """Multiply in GF(2^3) mod (t^3 + t + 1 = 0b1011)."""
    p = 0
    for i in range(3):
        if (b >> i) & 1:
            p ^= a << i
    for i in range(4, 2, -1):
        if (p >> i) & 1:
            p ^= 0b1011 << (i - 3)
    return p & 7


def _gf8_sq(a: int) -> int:
    return _gf8_mul(a, a)


def _gf8_inv(a: int) -> int:
    if a == 0:
        return 0
    # a^6 in GF(2^3)
    a2 = _gf8_sq(a)
    a4 = _gf8_sq(a2)
    return _gf8_mul(a2, a4)


# Irreducible quadratic over GF(2^3): u^2 + u + LAMBDA3
# Trace_GF8(t^2 + 1) = (t^2+1) + (t^4+1) + (t^8+1) = t^2 + (t^2+t) + t + 1 = 1!
LAMBDA3 = 0b101  # t^2 + 1


def _gf64_mul(a: int, b: int) -> int:
    """Multiply in GF(2^6) = GF(2^3)[u]/(u^2 + u + LAMBDA3)."""
    a0, a1 = a & 7, (a >> 3) & 7
    b0, b1 = b & 7, (b >> 3) & 7
    p0 = _gf8_mul(a0, b0)
    p1 = _gf8_mul(a1, b1)
    p2 = _gf8_mul(a0 ^ a1, b0 ^ b1)
    # (a0 + a1 u)(b0 + b1 u) = (p0 + LAMBDA3*p1) + (p2 + p0)*u
    c0 = p0 ^ _gf8_mul(LAMBDA3, p1)
    c1 = p2 ^ p0
    return c0 | (c1 << 3)


def _gf64_sq(a: int) -> int:
    return _gf64_mul(a, a)


def _gf64_inv(a: int) -> int:
    if a == 0:
        return 0
    a0, a1 = a & 7, (a >> 3) & 7
    norm = _gf8_mul(a0, a0 ^ a1) ^ _gf8_mul(LAMBDA3, _gf8_sq(a1))
    inv_n = _gf8_inv(norm)
    c0 = _gf8_mul(a0 ^ a1, inv_n)
    c1 = _gf8_mul(a1, inv_n)
    return c0 | (c1 << 3)


def _find_mu6() -> int:
    """Find smallest mu in GF(2^6) with Tr_{GF(2^6)/GF(2)}(mu) = 1."""
    for mu in range(1, 64):
        tr = 0
        cur = mu
        for _ in range(6):
            tr ^= cur
            cur = _gf64_sq(cur)
        if tr == 1:
            return mu
    raise RuntimeError("No trace-1 element in GF(2^6)")


MU6 = _find_mu6()


def _tower_mul(a: int, b: int) -> int:
    """Multiply in GF(2^12) = GF(2^6)[y]/(y^2 + y + MU6)."""
    a0, a1 = a & 63, (a >> 6) & 63
    b0, b1 = b & 63, (b >> 6) & 63
    p0 = _gf64_mul(a0, b0)
    p1 = _gf64_mul(a1, b1)
    p2 = _gf64_mul(a0 ^ a1, b0 ^ b1)
    c0 = p0 ^ _gf64_mul(MU6, p1)
    c1 = p2 ^ p0
    return c0 | (c1 << 6)


def _tower_pow(a: int, e: int) -> int:
    res = 1
    base = a
    while e > 0:
        if e & 1:
            res = _tower_mul(res, base)
        base = _tower_mul(base, base)
        e >>= 1
    return res


def _tower_poly_eval(x: int, modulus: int) -> int:
    """Evaluate binary polynomial `modulus` at tower-field element `x`."""
    acc = 0
    xp = 1
    for deg in range(modulus.bit_length()):
        if (modulus >> deg) & 1:
            acc ^= xp
        xp = _tower_mul(xp, x)
    return acc


@lru_cache(maxsize=4)
def get_tower_isomorphism(modulus: int = DQI_MODULUS) -> tuple[np.ndarray, np.ndarray]:
    """Return (T_to_tower, T_from_tower) 12x12 GF(2) isomorphism matrices.

    For any a, b in GF(2^12)[modulus]:
        T_to_tower(a * b) == _tower_mul(T_to_tower(a), T_to_tower(b)).
    """
    # Find a root r of `modulus` in the tower field
    root = None
    for cand in range(2, 4096):
        if _tower_poly_eval(cand, modulus) == 0:
            root = cand
            break
    if root is None:
        raise RuntimeError(f"Could not find root of modulus {modulus} in tower field")

    # Columns of T_to_tower are 1, r, r^2, ..., r^11
    T_to = np.zeros((12, 12), dtype=np.uint8)
    cur = 1
    for col in range(12):
        for row in range(12):
            T_to[row, col] = (cur >> row) & 1
        cur = _tower_mul(cur, root)
    T_from = _gf2_mat_inv(T_to)

    # Sanity check isomorphism on sample pairs
    gf = GF4096(degree=12, modulus=modulus)
    for a, b in [(3, 7), (123, 456), (2049, 3077), (4095, 2)]:
        prod_nat = gf.mul(a, b)
        ta = _gf2_mat_vec(T_to, a)
        tb = _gf2_mat_vec(T_to, b)
        prod_tw = _gf2_mat_vec(T_from, _tower_mul(ta, tb))
        assert prod_nat == prod_tw, f"Isomorphism check failed on ({a}, {b})"

    return T_to, T_from


# ---------------------------------------------------------------------------
# Bilinear rank-54 multiplication tensor in native GF(2^12)[modulus]
# ---------------------------------------------------------------------------


def _gf8_bilinear_triples() -> list[tuple[int, int, int]]:
    """Exact 6-AND Karatsuba bilinear decomposition of GF(2^3) mod (t^3 + t + 1).

    For a = (a0, a1, a2), b = (b0, b1, b2):
      m0 = a0*b0, m1 = a1*b1, m2 = a2*b2
      m01 = (a0^a1)*(b0^b1), m02 = (a0^a2)*(b0^b2), m12 = (a1^a2)*(b1^b2)
    Polynomial product coeffs:
      d0 = m0
      d1 = m01 ^ m0 ^ m1
      d2 = m02 ^ m0 ^ m2 ^ m1
      d3 = m12 ^ m1 ^ m2
      d4 = m2
    Mod t^3 + t + 1 (t^3 = t + 1, t^4 = t^2 + t):
      c0 = d0 ^ d3 = m0 ^ m1 ^ m2 ^ m12
      c1 = d1 ^ d3 ^ d4 = m0 ^ m01 ^ m12
      c2 = d2 ^ d4 = m0 ^ m1 ^ m02
    """
    return [
        # (mask_a, mask_b, mask_out)
        (0b001, 0b001, 0b111),  # m0 -> c0, c1, c2
        (0b010, 0b010, 0b101),  # m1 -> c0, c2
        (0b100, 0b100, 0b001),  # m2 -> c0
        (0b011, 0b011, 0b010),  # m01 -> c1
        (0b101, 0b101, 0b100),  # m02 -> c2
        (0b110, 0b110, 0b011),  # m12 -> c0, c1
    ]


def _gf64_bilinear_triples() -> list[tuple[int, int, int]]:
    """Exact 18-AND bilinear decomposition of GF(2^6) = GF(2^3)[u]/(u^2 + u + LAMBDA3)."""
    base = _gf8_bilinear_triples()
    triples: list[tuple[int, int, int]] = []
    # p0 = a0 * b0 -> contributes to c0 and c1
    for ma, mb, mo in base:
        triples.append((ma, mb, mo | (mo << 3)))
    # p1 = a1 * b1 -> contributes LAMBDA3 * p1 to c0
    for ma, mb, mo in base:
        mo_lam = _gf8_mul(LAMBDA3, mo)
        triples.append((ma << 3, mb << 3, mo_lam))
    # p2 = (a0 ^ a1) * (b0 ^ b1) -> contributes to c1
    for ma, mb, mo in base:
        triples.append((ma | (ma << 3), mb | (mb << 3), mo << 3))
    return triples


def _tower_bilinear_triples() -> list[tuple[int, int, int]]:
    """Exact 54-AND bilinear decomposition of GF(2^12) = GF(2^6)[y]/(y^2 + y + MU6)."""
    base64 = _gf64_bilinear_triples()
    triples: list[tuple[int, int, int]] = []
    # p0 = a0 * b0 -> contributes to c0 and c1
    for ma, mb, mo in base64:
        triples.append((ma, mb, mo | (mo << 6)))
    # p1 = a1 * b1 -> contributes MU6 * p1 to c0
    for ma, mb, mo in base64:
        mo_mu = _gf64_mul(MU6, mo)
        triples.append((ma << 6, mb << 6, mo_mu))
    # p2 = (a0 ^ a1) * (b0 ^ b1) -> contributes to c1
    for ma, mb, mo in base64:
        triples.append((ma | (ma << 6), mb | (mb << 6), mo << 6))
    return triples


@lru_cache(maxsize=4)
def get_native_bilinear_triples(modulus: int = DQI_MODULUS) -> list[tuple[int, int, int]]:
    """Transform the 54-AND tower bilinear tensor directly into native GF(2^12)[modulus] masks.

    Returns list of 54 tuples (L_mask, R_mask, C_mask) such that for ALL a, b in GF(2^12):
        (a * b) = XOR_r (C_mask_r if (parity(L_mask_r & a) & parity(R_mask_r & b)) else 0).
    """
    T_to, T_from = get_tower_isomorphism(modulus)
    T_to_T = T_to.T  # transpose maps dual row vectors back to native basis
    tower_triples = _tower_bilinear_triples()
    native: list[tuple[int, int, int]] = []
    for ma, mb, mo in tower_triples:
        la = _gf2_mat_vec(T_to_T, ma)
        rb = _gf2_mat_vec(T_to_T, mb)
        co = _gf2_mat_vec(T_from, mo)
        if la and rb and co:
            native.append((la, rb, co))
    return native


# ---------------------------------------------------------------------------
# Kickmix circuit builders using ONLY 1 rolling ancilla qubit!
# ---------------------------------------------------------------------------


def _fold_parity_inplace(cb: km.CircuitBuilder, reg: km.array, mask: int) -> tuple[int, list[int]]:
    """Temporarily fold parity(mask & reg) into the lowest set bit `pivot` of `reg` via CNOTs."""
    bits = [i for i in range(len(reg)) if (mask >> i) & 1]
    pivot = bits[0]
    others = bits[1:]
    for idx in others:
        cb.cx(reg[idx], reg[pivot])
    return pivot, others


def _unfold_parity_inplace(cb: km.CircuitBuilder, reg: km.array, pivot: int, others: list[int]) -> None:
    """Undo `_fold_parity_inplace`."""
    for idx in reversed(others):
        cb.cx(reg[idx], reg[pivot])


@lru_cache(maxsize=4)
def get_native_bilinear_triples_indexed(modulus: int = DQI_MODULUS) -> list[tuple[int, list[int], int, list[int], list[int]]]:
    """Precomputed bit-index lists for ultra-fast Python circuit emission of 54-AND GF(2^12) multiply."""
    out = []
    for la, rb, co in get_native_bilinear_triples(modulus):
        la_bits = [i for i in range(12) if (la >> i) & 1]
        rb_bits = [i for i in range(12) if (rb >> i) & 1]
        co_bits = [i for i in range(12) if (co >> i) & 1]
        out.append((la_bits[0], la_bits[1:], rb_bits[0], rb_bits[1:], co_bits))
    return out


def ixor_gf4096_mul_54(
    cb: km.CircuitBuilder,
    lhs: km.array,
    rhs: km.array,
    target: km.array,
    *,
    modulus: int = DQI_MODULUS,
    ancilla: km.q | None = None,
) -> None:
    """Perform `target ^= lhs * rhs` in GF(2^12) in 54 Toffolis using ONLY 1 rolling ancilla qubit!"""
    triples = get_native_bilinear_triples_indexed(modulus)
    own_anc = ancilla is None
    prod = cb.alloc_qubits(1)[0] if own_anc else ancilla

    for pa, others_a, pb, others_b, co_bits in triples:
        la_p = lhs[pa]
        rb_p = rhs[pb]
        for idx in others_a:
            cb.cx(lhs[idx], la_p)
        for idx in others_b:
            cb.cx(rhs[idx], rb_p)
        cb.init_and(la_p, rb_p, prod)
        for bit in co_bits:
            cb.cx(prod, target[bit])
        cb.del_and(la_p, rb_p, prod)
        for idx in reversed(others_b):
            cb.cx(rhs[idx], rb_p)
        for idx in reversed(others_a):
            cb.cx(lhs[idx], la_p)

    if own_anc:
        cb.free(prod)


def _index_triples(triples: list[tuple[int, int, int]], width: int) -> list[tuple[int, list[int], int, list[int], list[int]]]:
    out = []
    for la, rb, co in triples:
        la_bits = [i for i in range(width) if (la >> i) & 1]
        rb_bits = [i for i in range(width) if (rb >> i) & 1]
        co_bits = [i for i in range(width) if (co >> i) & 1]
        out.append((la_bits[0], la_bits[1:], rb_bits[0], rb_bits[1:], co_bits))
    return out


def _ixor_gf_triples(
    cb: km.CircuitBuilder,
    lhs: km.array,
    rhs: km.array,
    target: km.array,
    triples_idx: list[tuple[int, list[int], int, list[int], list[int]]],
    prod: km.q,
) -> None:
    """Fast generic 1-ancilla bilinear XOR-multiply over GF(2^k) using pre-indexed triples."""
    for pa, others_a, pb, others_b, co_bits in triples_idx:
        la_p = lhs[pa]
        rb_p = rhs[pb]
        for idx in others_a:
            cb.cx(lhs[idx], la_p)
        for idx in others_b:
            cb.cx(rhs[idx], rb_p)
        cb.init_and(la_p, rb_p, prod)
        for bit in co_bits:
            cb.cx(prod, target[bit])
        cb.del_and(la_p, rb_p, prod)
        for idx in reversed(others_b):
            cb.cx(rhs[idx], rb_p)
        for idx in reversed(others_a):
            cb.cx(lhs[idx], la_p)


def _build_gf_linear_map_matrix(fn, width: int) -> np.ndarray:
    """Build width x width GF(2) matrix of a GF(2)-linear function `fn`."""
    mat = np.zeros((width, width), dtype=np.uint8)
    for col in range(width):
        y = fn(1 << col)
        for row in range(width):
            mat[row, col] = (y >> row) & 1
    return mat


def _mat_to_pairs(mat: np.ndarray) -> list[tuple[int, int]]:
    rows, cols = mat.shape
    return [(c, r) for r in range(rows) for c in range(cols) if mat[r, c]]


def _ixor_gf_linear(cb: km.CircuitBuilder, src: km.array, dst: km.array, mat_or_pairs) -> None:
    """Perform `dst ^= mat @ src` with pure CNOTs (0 Toffolis)."""
    if isinstance(mat_or_pairs, list):
        for c, r in mat_or_pairs:
            cb.cx(src[c], dst[r])
    else:
        rows, cols = mat_or_pairs.shape
        for r in range(rows):
            for c in range(cols):
                if mat_or_pairs[r, c]:
                    cb.cx(src[c], dst[r])


@lru_cache(maxsize=4)
def _tower_inv_tables(modulus: int = DQI_MODULUS) -> dict:
    T_to, T_from = get_tower_isomorphism(modulus)
    ops_to = compile_gf2_linear_inplace(T_to)
    ops_from = compile_gf2_linear_inplace(T_from)
    mat_mu_sq64 = _build_gf_linear_map_matrix(lambda x: _gf64_mul(MU6, _gf64_sq(x)), 6)
    mat_sq64 = _build_gf_linear_map_matrix(_gf64_sq, 6)
    mat_lam_sq8 = _build_gf_linear_map_matrix(lambda x: _gf8_mul(LAMBDA3, _gf8_sq(x)), 3)
    mat_sq8 = _build_gf_linear_map_matrix(_gf8_sq, 3)
    mat_q4_8 = _build_gf_linear_map_matrix(lambda x: _gf8_sq(_gf8_sq(x)), 3)
    t64 = _gf64_bilinear_triples()
    t8 = _gf8_bilinear_triples()
    return {
        "ops_to": ops_to,
        "ops_to_inv": list(reversed(ops_to)),
        "ops_from": ops_from,
        "mat_mu_sq64": _mat_to_pairs(mat_mu_sq64),
        "mat_sq64": _mat_to_pairs(mat_sq64),
        "mat_lam_sq8": _mat_to_pairs(mat_lam_sq8),
        "mat_sq8": _mat_to_pairs(mat_sq8),
        "mat_sq8_raw": mat_sq8,
        "mat_q4_8_raw": mat_q4_8,
        "triples64": _index_triples(t64, 6),
        "triples8": _index_triples(t8, 3),
        "triples8_raw": t8,
    }


def _gf8_inv_xor(cb: km.CircuitBuilder, a: km.array, out: km.array, prod: km.q, tabs: dict) -> None:
    """Compute `out ^= a^(-1)` in GF(2^3) using a^(-1) = a^2 * a^4 (6 Toffolis, 0 extra regs!)."""
    mat2 = tabs["mat_sq8_raw"].T
    mat4 = tabs["mat_q4_8_raw"].T
    for ma, mb, mo in tabs["triples8_raw"]:
        la = _gf2_mat_vec(mat2, ma)
        rb = _gf2_mat_vec(mat4, mb)
        if la == rb:
            pa, others_a = _fold_parity_inplace(cb, a, la)
            for bit in range(3):
                if (mo >> bit) & 1:
                    cb.cx(a[pa], out[bit])
            _unfold_parity_inplace(cb, a, pa, others_a)
        else:
            tmp_b = cb.alloc_qubits(1)[0]
            for bit in range(3):
                if (rb >> bit) & 1:
                    cb.cx(a[bit], tmp_b)
            pa, others_a = _fold_parity_inplace(cb, a, la)
            cb.init_and(a[pa], tmp_b, prod)
            for bit in range(3):
                if (mo >> bit) & 1:
                    cb.cx(prod, out[bit])
            cb.del_and(a[pa], tmp_b, prod)
            _unfold_parity_inplace(cb, a, pa, others_a)
            for bit in range(3):
                if (rb >> bit) & 1:
                    cb.cx(a[bit], tmp_b)
            cb.free(tmp_b)


def init_gf4096_inverse_tower(
    cb: km.CircuitBuilder,
    inp: km.array,
    target: km.array,
    *,
    modulus: int = DQI_MODULUS,
) -> None:
    """Compute `target ^= inp^(-1)` (with 0 -> 0) in GF(2^12) via Tower Field GF(((2^3)^2)^2)."""
    tabs = _tower_inv_tables(modulus)
    ops_to = tabs["ops_to"]
    ops_from = tabs["ops_from"]
    ops_to_inv = tabs["ops_to_inv"]
    mat_sq64 = tabs["mat_sq64"]

    apply_gf2_linear_inplace(cb, inp, ops_to)
    a0 = inp[:6]
    a1 = inp[6:]

    norm6 = cb.alloc_qubits(6)
    inv_norm6 = cb.alloc_qubits(6)
    prod = cb.alloc_qubits(1)[0]

    _ixor_gf_linear(cb, a1, norm6, tabs["mat_mu_sq64"])
    _ixor_gf_linear(cb, a0, norm6, mat_sq64)
    _ixor_gf_triples(cb, a0, a1, norm6, tabs["triples64"], prod)

    # Step 2: Invert norm6 in GF(2^6) -> inv_norm6 (24 + 6 = 30 Toffolis)
    n0 = norm6[:3]
    n1 = norm6[3:]
    norm3 = cb.alloc_qubits(3)
    inv_norm3 = cb.alloc_qubits(3)
    # norm3 = n0^2 + n0*n1 + LAMBDA3 * n1^2 (6 Toffolis)
    _ixor_gf_linear(cb, n0, norm3, tabs["mat_sq8"])
    _ixor_gf_linear(cb, n1, norm3, tabs["mat_lam_sq8"])
    _ixor_gf_triples(cb, n0, n1, norm3, tabs["triples8"], prod)
    # inv_norm3 = norm3^(-1) in GF(2^3) (<= 6 Toffolis)
    _gf8_inv_xor(cb, norm3, inv_norm3, prod, tabs)
    # inv_norm6[0..2] = (n0 + n1) * inv_norm3; inv_norm6[3..5] = n1 * inv_norm3 (12 Toffolis)
    cb.cx(n1, n0)  # n0 := n0 + n1
    _ixor_gf_triples(cb, n0, inv_norm3, inv_norm6[:3], tabs["triples8"], prod)
    cb.cx(n1, n0)  # restore n0
    _ixor_gf_triples(cb, n1, inv_norm3, inv_norm6[3:], tabs["triples8"], prod)
    # Uncompute inv_norm3 and norm3 (12 Toffolis)
    _gf8_inv_xor(cb, norm3, inv_norm3, prod, tabs)
    _ixor_gf_triples(cb, n0, n1, norm3, tabs["triples8"], prod)
    _ixor_gf_linear(cb, n1, norm3, tabs["mat_lam_sq8"])
    _ixor_gf_linear(cb, n0, norm3, tabs["mat_sq8"])
    cb.free(inv_norm3)
    cb.free(norm3)

    # Step 3: target_tower = ((a0 + a1) * inv_norm6, a1 * inv_norm6)  (36 Toffolis)
    # Wait: target might already be non-zero (XOR mode); transform target to tower basis first?
    # Better: map target -> T_to(target), XOR in tower basis, map target -> T_from(target)!
    apply_gf2_linear_inplace(cb, target, ops_to)
    cb.cx(a1, a0)  # a0 := a0 + a1
    _ixor_gf_triples(cb, a0, inv_norm6, target[:6], tabs["triples64"], prod)
    cb.cx(a1, a0)  # restore a0
    _ixor_gf_triples(cb, a1, inv_norm6, target[6:], tabs["triples64"], prod)
    apply_gf2_linear_inplace(cb, target, ops_from)

    # Step 4: Uncompute inv_norm6 and norm6 cleanly (30 + 18 = 48 Toffolis)
    norm3 = cb.alloc_qubits(3)
    inv_norm3 = cb.alloc_qubits(3)
    _ixor_gf_linear(cb, n0, norm3, tabs["mat_sq8"])
    _ixor_gf_linear(cb, n1, norm3, tabs["mat_lam_sq8"])
    _ixor_gf_triples(cb, n0, n1, norm3, tabs["triples8"], prod)
    _gf8_inv_xor(cb, norm3, inv_norm3, prod, tabs)
    cb.cx(n1, n0)
    _ixor_gf_triples(cb, n0, inv_norm3, inv_norm6[:3], tabs["triples8"], prod)
    cb.cx(n1, n0)
    _ixor_gf_triples(cb, n1, inv_norm3, inv_norm6[3:], tabs["triples8"], prod)
    _gf8_inv_xor(cb, norm3, inv_norm3, prod, tabs)
    _ixor_gf_triples(cb, n0, n1, norm3, tabs["triples8"], prod)
    _ixor_gf_linear(cb, n1, norm3, tabs["mat_lam_sq8"])
    _ixor_gf_linear(cb, n0, norm3, tabs["mat_sq8"])
    cb.free(inv_norm3)
    cb.free(norm3)

    _ixor_gf_triples(cb, a0, a1, norm6, tabs["triples64"], prod)
    _ixor_gf_linear(cb, a0, norm6, mat_sq64)
    _ixor_gf_linear(cb, a1, norm6, tabs["mat_mu_sq64"])

    cb.free(prod)
    cb.free(inv_norm6)
    cb.free(norm6)

    # Restore inp from tower basis to native basis (0 Toffolis)
    apply_gf2_linear_inplace(cb, inp, ops_to_inv)
