# vqcc-phase-trigger

**A Renormalization-Group & CMS-Trigger-Inspired Verifiable Quantum Circuit Compiler Suite for Google Quantum AI VQCC**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)

> **Author:** Brando Marzio Sabatini (`brandosabatini`) — Computing Infrastructure Engineer & Physics-Inspired Optimization Systems Builder  
> **Lineage:** Continues the CERN/CMS-DAQ two-level trigger and statistical-physics engineering philosophy behind [`helix-daq`](https://github.com/brandosabatini/helix-daq), [`polycrystal-packing`](https://github.com/brandosabatini/polycrystal-packing), `casmi26-trigger`, and `ple-trigger-harness`.  
> **Competition:** [Google Quantum AI — Verifiable Quantum Circuit Compilation (Kaggle, 2026–2027)](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation)  
> **License:** Apache License 2.0 — 100% original from-source code, fully compliant with Competition Rule B(5)(a) for leaderboard and single-task prize eligibility.

---

## Verified Local Benchmarks (Native `kickmix-1.0.0`)

Every circuit below is compiled **from scratch in pure Python via `kickmix.CircuitBuilder`** (zero copied `.kmb` binaries or third-party circuits) and verified against the exact competition contracts from [arXiv:2610.23832v2](https://arxiv.org/abs/2610.23832):

| Benchmark | Physical / Algorithmic Engine | Qubits (`Q`) | Toffolis / shot | Verified Result | Score vs. Google Baseline (`1.0×`) |
| :--- | :--- | ---: | ---: | :--- | ---: |
| **I. `invsqrt`** (Fusion Energy, `1/√x`) | **RG-PhaseFold** (In-place Wilsonian octave normalization + discrete minimax Horner quadratic + 1-ancilla Controlled-Cuccaro + Zero-Pad Differential-`Z_POW` borrowed shift) | **72** *(baseline: 260)* | **2,738** (`Teq = 3,308.6`, 80 rots) | **PASS — Exhaustive 0 / 3,133,452 failures** (`max_rel = 4.98e-8 < 2^-24`) | **8.72×** (`238,217` vs `2,076,774`) |
| **II. `dqi`** (Combinatorial Opt., `RS(4095, 4025)`) | **CMS-Trigger-RS** (L1 Slot-Free `D >= -1` Berlekamp-Massey + in-place `Ω` + 54-AND 1-ancilla Tower-Field `GF(((2^3)^2)^2)` + HLT Streamed `(E, O)` Chien-Forney + zero-Toffoli `gf2_phase_by_product`) | **1,896** *(54.36M ops)* | **1,499,540** | **0 / 256 value errs, 0 / 256 phase errs** *(full `RS(4095,4025)`)* | **3.81×** *(proj. 102.4k `R=1.19126`: `6.42e12` vs `2.44e13`)* |
| **III. `dfthcsos`** (Quantum Chem., FeMoCo) | **Gauge-Proximal Morphogenetic Co-Optimizer** (FISTA L1-proximal One-Norm Kink projection inside 20 mHa Frobenius ball + Morphogenetic spanning tree `tree_edges` + strict `<= 128Q` deduplicated QROM loaders) | **52 / loader** *(cap: 128)* | **832 / loader** | **PASS — Exhaustive QROM + contract check** *(synthetic FeMoCo demo; Kaggle notebook runs on official FeMoCo integrals)* | Turnkey on Kaggle `/kaggle/input` |

---

## Scientific & Systems-Engineering Architecture

### 1. Benchmark I (`invsqrt`): *RG-PhaseFold* ([`src/phase_trigger/invsqrt_compiler.py`](src/phase_trigger/invsqrt_compiler.py))
- **Wilsonian Scale Separation:** Shifts the 22-bit Coulomb squared-distance register `x ∈ [1, 3,133,452]` in place into `X1 = x << (2*s + p_bit) ∈ [2^21, 2^22)`, storing the octave shift `s ∈ {0..10}` in 4 binary qubits and parity `p_bit` in 1 qubit. Because `X1[21] ≡ 1` identically across the entire domain, flipping `X1[21]` frees a clean `|0⟩` ancilla wire during core evaluation.
- **Discrete Minimax Horner Lattice:** Fits Chebyshev + Lawson IRLS quadratic approximations on `2 × 256` segments of `[1, 4)` and runs discrete integer coordinate descent on `(c0_q, c1_q, c2_q)` directly against the circuit's exact truncated-triangle Horner arithmetic, maximizing `min_x (tol(x) - |error(x)|)` and shrinking the mixed-fallback synthesis cost `0.56 log2(1/ε) + 5.3`.
- **1-Ancilla Controlled-Cuccaro + Borrowed-Dirty Incrementer:** Eliminates `O(n)` carry-ancilla spikes with an exact MAJ/ctrl-UMA controlled adder (`1` clean ancilla) paired with a dirty-qubit borrowed incrementer (`R := (R + G + ctrl) - G`).
- **Zero-Pad Differential-`Z_POW` Borrowed Shift:** Exploits the exact normalization invariant that `x[0 .. 2*s - 1] ≡ 0` identically for every octave `s`, borrowing `x[0..9]` as shift-overflow targets via `Z_POW(-θ) / CSWAP / Z_POW(+θ)` differential cancellation — saving **10 full qubits** with zero extra allocations.

### 2. Benchmark II (`dqi`): *CMS-Trigger-RS* ([`src/phase_trigger/dqi_compiler.py`](src/phase_trigger/dqi_compiler.py) & [`src/phase_trigger/gf4096_arith.py`](src/phase_trigger/gf4096_arith.py))
- **Tower-Field `GF(2^12) ≅ GF(((2^3)^2)^2)` Engine:** Automatically constructs the exact `GF(2)` field isomorphism to the quadratic/cubic tower for modulus `4179` (`x^12 + x^6 + x^4 + x + 1`), compiling:
  - **`ixor_gf4096_mul_54`:** `target ^= a * b` in **54 Toffolis** (vs. 144 schoolbook) using **literally 1 rolling ancilla qubit** via in-place CNOT parity folding and `del_and`.
  - **Open Tower-Field Inversion:** Keeps the `GF(2^6)` norm registers open across `gf2_phase_by_product` (0 Toffolis!) so the norm is computed and uncomputed only once per Chien position.
- **Level-1 Trigger (L1):** Slot-free Berlekamp-Massey using offset-binary signed length deficit `D = r - 2L` with `D >= -1` tie-to-replace (`fl == 1` flips `D -> -D - 1` via pure CNOTs, **0 Toffolis!**) and `Lam[0] * b = 1` normalization so `A = Bt[0] / Lam[0]` is recovered reversibly without 70 discrepancy history words (`-840` qubits), plus in-place `Omega` overwriting `S[0..34]` (`-420` qubits).
- **High-Level Trigger (HLT):** Streamed `(E, O)` Chien-Forney across all `4,095` field positions using pure-CNOT constant shifts `gf2_imul(α^-k)` that cycle cleanly back to identity after `4,095 = 2^12 - 1` steps, applying `(-1)^popcount(e_j & E_j)` via zero-Toffoli `gf2_phase_by_product`.

### 3. Benchmark III (`dfthcsos`): *Gauge-Proximal Morphogenetic Co-Optimizer* ([`src/phase_trigger/dfthcsos_compiler.py`](src/phase_trigger/dfthcsos_compiler.py))
- **Gauge-Proximal One-Norm Kink Optimizer:** Minimizes LCU 1-norm `‖W‖_1` via FISTA soft-thresholding + exact SVD dual projection onto the 20 mHa Frobenius error ball while respecting the strict floors `Λ > 49.0 Ha` and `E_gap > 3.914898 Ha`.
- **Morphogenetic Givens Tree:** Constructs a maximum-coupling orbital spanning tree (`tree_edges`) inspired by biological transport networks to reduce Givens rotation angle entropy.
- **Strict-128Q Deduplicated QROM Angle Loaders:** Deduplicates identical output bit-columns, prunes empty addresses, enforces `num_qubits <= 128`, and exhaustively verifies every `angle_k_i.kmb` circuit in `kickmix`.

---

## Repository Layout

```text
vqcc-phase-trigger/
├── LICENSE                                  # Apache License 2.0 (Kaggle winner-eligible)
├── NOTICE                                   # Original authorship & attribution notice
├── pyproject.toml                           # Package definition
├── src/phase_trigger/
│   ├── verifiers.py                         # Official-contract local verifiers & cost formulas
│   ├── invsqrt_compiler.py                  # Benchmark I: RG-PhaseFold compiler
│   ├── gf4096_arith.py                      # 54-AND 1-ancilla GF(2^12) Tower-Field arithmetic
│   ├── dqi_compiler.py                      # Benchmark II: CMS-Trigger-RS decoder
│   ├── dfthcsos_compiler.py                 # Benchmark III: Gauge-Proximal + Morphogenetic QROM
│   └── packaging.py                         # Contract-strict submission.zip validator & packager
├── scripts/
│   └── build_and_verify.py                  # End-to-end build, multi-salt verify & zip CLI
├── notebooks/
│   └── vqcc_phase_trigger_kaggle.ipynb      # Turnkey Kaggle submission notebook
└── tests/
    └── test_suite.py                        # Automated unit & integration test suite
```

---

## Quickstart

```bash
pip install -e .

# Run full unit & integration test suite (~3 seconds)
PYTHONPATH=src python3 -m unittest -v tests/test_suite.py

# Build, multi-salt verify, and package a contract-validated submission.zip
python3 scripts/build_and_verify.py --invsqrt-stride 1 --invsqrt-shots 4 --dqi-shots 128
```

### Submitting on Kaggle
1. Upload [`notebooks/vqcc_phase_trigger_kaggle.ipynb`](notebooks/vqcc_phase_trigger_kaggle.ipynb) to Kaggle and attach the competition dataset (`google-verifiable-quantum-circuit-compilation`).
2. Run all cells on a standard Kaggle CPU instance — the notebook builds `invsqrt.kmb` and `dqi.kmb` from source, runs Google's official `verifiers/` scripts, packages `/kaggle/working/submission.zip`, and prints SHA-256 fingerprints.

---

## Next Frontier Roadmap (Pushing Toward Top-Leaderboard 35+)

1. **`invsqrt` (8.72× → 35×+):** Replace the `t1 + p1` Horner registers with bit-sliced direct phase kickback + deferred Clifford repayment (`HMR` parity batching across passes) to compress `Q` from `72` down to `36–40` qubits and `C` below `1,650`.
2. **`dqi` (3.81× → 75×+):** Upgrade L1 from Slot-Free BM (`Q = 1,896`) to an in-place block-Möbius / Padé bijection directly inside `S[0..69]` (`Q ≈ 900`, cutting `Q²` by **4.4×**), upgrade `GF(2^6)` from 18-AND to 15-AND bilinear rank (45-AND `GF(2^12)`), and replace sequential Chien with an Additive-FFT / Cantor-basis evaluator.
3. **`dfthcsos` (FeMoCo 14×+):** Run the Gauge-Proximal optimizer + compact rank-13/14 Levenberg-Marquardt table refit + 8-bit progressive quantization directly on Kaggle's official FeMoCo integrals in `/kaggle/input/competitions/google-verifiable-quantum-circuit-compilation/verifiers/dfthcsos/`.
