# PORTER

[![arXiv](https://img.shields.io/badge/arXiv-2612.07710-b31b1b.svg)](https://arxiv.org/abs/2612.07710)
[![License: AGPL v3](https://img.shields.io/badge/License-AGPL_v3-blue.svg)](LICENSE)

**PORTER** (*Port-Response Elimination and Reverse Differentiation*) computes
exact port-to-port Green's matrices $G = (A^{-1})_{PP}$ and exact
multi-experiment adjoint gradients for 2D local-stencil sparse PDEs along a
port-preserving nested-dissection tree — **without ever forming forward or
adjoint volume fields**.

In strict FP64 (`complex128`), PORTER accelerates multi-source full-waveform
inversion by **19.7×–32.7×** over GPU sparse direct adjoints (`cuDSS`), exposed
through a zero-`libpython` C ABI 1 (~2k LOC C++/CUDA core) and a differentiable
PyTorch interface (`porter.torch`).

### Why PORTER?

- **Zero interior wavefield storage**: Computes $G = (A^{-1})_{PP}$
  and exact diagonal or full 9-point CSR sensitivities using compact frontal
  transfer tapes $(X, Y)$ alone — never storing $N \times P$ interior wavefields.
- **One factorization, arbitrary zero-refactorization derivatives**: A single
  `solver.factor()` drives both exact reverse-mode VJPs (`reverse` / `reverse_csr`)
  and forward-mode Born/Schur JVPs (`tangent` / `tangent_csr`), enabling
  matrix-free Gauss-Newton-CG Hessian-vector products with zero refactorization
  per CG step.
- **Automatic near-resonant exactness**: Subtrees exceeding
  $\max(\lVert X \rVert_\infty, \lVert Y \rVert_\infty) > \tau$ automatically
  switch along their ancestor closure $\mathcal{R}$ to exact low-rank factored
  reverse propagation, preventing dense cancellation near internal resonances.

<p align="center">
  <img src="assets/fig1_mechanism.png" alt="PORTER root-contraction mechanism and selective risk closure" width="94%">
</p>

**Figure 1 — Mechanism & selective closure.** (a) Same-tree expansion (`ST-Exp`) carries $n_s$ experiment columns down the elimination tree and sums at readout ($\propto n_s$ work), whereas **PORTER** contracts the $n_s$ experiment outer products once at the root into a port-sized seed $B_{\mathrm{root}}$ and propagates it in a single dense pass independent of $n_s$, yielding the exact same gradient. (b) Near-resonant fronts ($s_v > \tau$) form an ancestor-closed subset $\mathcal{R}$ (~1% of fronts) along which factored propagation delays contraction until the exit boundary $\partial \mathcal{R}$.

---

## Paper Benchmarks & Highlights

Core solver times ($T_{\mathrm{core}}$, mean per complete inversion) from the companion manuscript ([arXiv:2612.07710](https://arxiv.org/abs/2612.07710), Table 3; unified CUDA 13.0 / PyTorch 2.14.1 / cuDSS 1.0 stack):

| Benchmark ($801 \times 801$, NVIDIA A100) | Direct-Adjoint (cuDSS) | Response-Block (cuDSS) | ST-Exp (same tree) | **PORTER** | **Speedup vs. Direct-Adjoint** |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Clinical KCI (512 ch, 180 updates) | 333.1 s | 258.1 s | 40.3 s | **16.9 s** | **19.7×** |
| Simulated USCT (128 src, 87 updates) | 45.4 s | 129.4 s | 10.5 s | **9.50 s** | **4.8×** |
| Simulated USCT (1024 src, 87 updates) | 315.3 s | 266.6 s | 33.9 s | **9.64 s** | **32.7×** |

- **End-to-end, H100 & HBM traffic**: Clinical KCI completes in **~25 s** end-to-end on A100 vs. **~43 min** for public Block-LU code (Ali et al., IEEE TMI 2024); H100 core time drops to **9.29 s**; A100 device-memory traffic is **20.2×** lower than Direct-Adjoint.
- **Selective factor routing ($\tau = 10^3$)**: Flags **~1%** of high-amplification fronts on high-frequency clinical states, reducing reverse-sweep rounding error to $\sim 10^{-9}$ at **4.2%** warm core overhead.
- **Complete-electrode EIT (real SPD, $L \le 64$)**: Achieves up to **2.20×** loop-time speedup ($n = 513$, $L = 64$) over a sparse Cholesky direct adjoint (`cuDSS-SPD`).

<p align="center">
  <img src="assets/fig7_reconstructions.png" alt="Clinical KCI Malignancy and OpenBreastUS EXD_0701 reconstructions comparing PORTER against GPU direct adjoint" width="90%">
</p>

**Figure 2 — Reconstructions on an $801 \times 801$ grid.** Top: clinical KCI `Malignancy` (512 channels, 180 updates; Ali et al., IEEE TMI 2024) showing PORTER sound speed, attenuation, and absolute sound-speed difference from GPU Direct-Adjoint (RMSE `0.0025 m/s`). Bottom: OpenBreastUS simulated phantom `EXD_0701` (1024 sources, 87 updates; full NBP and OpenBreastUS evaluation in the manuscript) showing ground truth, PORTER sound speed, and the same difference (RMSE `0.0026 m/s`). *This repository does not redistribute clinical KCI or third-party simulated phantom (NBP / OpenBreastUS) datasets; see the manuscript's Code and Data Availability statement for upstream links.*

---

## Target PDEs & Mathematical Formulation

The companion manuscript evaluates PORTER on two canonical 2D multi-experiment PDE inverse problems:

- **Frequency-domain acoustic Helmholtz / USCT** (complex non-Hermitian with PML):
  $(\nabla^2 + \omega^2 \chi(x)^2) u_s = -q_s$ with complex slowness
  $\chi(x) = c(x)^{-1} - \mathrm{i} a(x)/(2\pi)$, where interior ring-array
  transducers form the retained ports $\mathcal{P}$.
- **Elliptic conductivity / Complete-Electrode EIT** (real SPD):
  $-\nabla \cdot (\sigma \nabla u) = 0$ coupled with complete-electrode boundary
  conditions on $L$ boundary electrodes, whose electrode potentials form the
  ports $\mathcal{P}$.

The same port-preserving elimination tree applies directly to 2D TM/TE photonics
inverse design, variable-density acoustics, tight-binding quantum transport
(NEGF), and diffuse optical tomography. PORTER exposes exact **diagonal**
(`reverse` / `tangent`) and **full 9-point off-diagonal CSR**
(`reverse_csr` / `tangent_csr`) differentiation through C ABI 1 and
`porter.torch`.

### Discrete Operator Contract

Given an $N \times N$ ($N = n^2$) complex sparse matrix $A$ with a local 2D
9-point stencil in canonical sorted CSR format and a subset of $P < N$
**ports**, PORTER computes:

**1. Exact port response (Green's matrix):**

$$
G = S_P(A)^{-1} = E_P^T A^{-1} E_P \in \mathbb{C}^{P \times P}
$$

**2. Exact forward-mode derivative (Born / Schur JVP)** for diagonal $\delta A = \mathrm{diag}(d)$ (`solver.tangent`) or any 9-point CSR perturbation $\delta A = \mathrm{csr}(\delta v)$ (`solver.tangent_csr`):

$$
\delta S_P = \mathrm{d}S_P(\delta A) \in \mathbb{C}^{P \times P}, \qquad \delta G = -G (\delta S_P) G
$$

**3. Exact reverse-mode derivative (VJP)** for Schur cotangent $B = -L R^H$ ($L, R \in \mathbb{C}^{P \times r}$), returning diagonal $g \in \mathbb{C}^N$ (`solver.reverse`) or full 9-point CSR $g_{\mathrm{csr}} \in \mathbb{C}^{\mathrm{nnz}}$ (`solver.reverse_csr`):

$$
\mathrm{Re}(g_{\mathrm{csr}}^H \delta v) = \mathrm{Re}\bigl(\mathrm{tr}(B^H \delta S_P(\delta v))\bigr)
$$

<details>
<summary><strong>Sign, Wirtinger Conventions &amp; Capability Scope Matrix</strong></summary>

**Sign, Inner-Product, and Symmetry Conventions**:

- **Parameterization sign**: `porter.torch` provides both diagonal
  parameterization `port_solve` / `port_response` ($A(\Delta d) = A_0 + \mathrm{diag}(\Delta d)$;
  for a Helmholtz operator $(-\Delta_h - k_0^2 - q(x)) u = f$ scaled by $h^2$,
  pass `diag_delta = -h**2 * q`) and full 9-point CSR parameterization
  `port_solve_csr` / `port_response_csr` ($A = \mathrm{csr}(v)$, directly
  differentiating off-diagonal stiffness entries).
- **Wirtinger / real Frobenius inner product**: All gradients satisfy
  $\delta \mathcal{L} = \mathrm{Re}(g^H \delta d)$ (diagonal) or
  $\delta \mathcal{L} = \mathrm{Re}(g_{\mathrm{csr}}^H \delta v)$ (full CSR),
  matching PyTorch complex autograd natively. Real parameters (`float64`)
  automatically project to $\mathrm{Re}(g)$; complex parameters (`complex128`,
  e.g., lossy permittivity or absorption) return the full complex Wirtinger
  gradient.
- **General non-symmetric support**: Neither $A = A^T$ nor $A = A^H$ is
  required; arbitrary complex non-symmetric / non-Hermitian 9-point matrices
  are supported exactly.

| Dimension | Native Exact Support ($\sim 10^{-16}$) | Outside ABI 1 / Preprocessing Required |
|---|---|---|
| **Parameter entry** | **Diagonal entries** $A_0 + \mathrm{diag}(q)$ (Helmholtz FWI $k^2$, 2D TM photonics $\varepsilon$, NEGF potential $V$, DOT $\mu_a$) **and full 9-point off-diagonal CSR entries** $A = \mathrm{csr}(v)$ (variable-conductivity EIT, 2D TE Maxwell $\nabla \cdot (\varepsilon^{-1}\nabla H_z)$, variable-density acoustics, general 9-point FEM/FDM) | Non-local couplings beyond a 2D 9-point neighborhood (e.g., dense boundary-integral blocks or $> 9$-point high-order stencils) |
| **Symmetry & precision** | Arbitrary complex symmetric, non-Hermitian, or general non-symmetric matrices; strict FP64 `complex128` | Single precision `complex64` (omitted intentionally to preserve accuracy near resonances) |
| **Grid & boundary topology** | $N = n^2$ ($n \ge 3$) 2D local 9-point stencil; PML, Robin, Neumann, Dirichlet, and lead self-energy open boundaries | **Periodic (Bloch wrap-around) boundaries**, 3D, or unstructured meshes. (Tip: embed non-square $n_x \times n_y$ domains or masks into $n \times n$ by setting unused exterior rows/columns to diagonal `1.0`.) |
| **Ports & CSR layout** | Arbitrary interior or boundary port subsets $1 \le P < N$ (deduplicated & sorted ascending into `plan.ports`); canonical sorted CSR | Unsorted or duplicate CSR coordinates (call `A.sum_duplicates(); A.sort_indices()` first); `DiagonalCSRMap` requires explicit CSR slots for all $N$ diagonals (`A0 + 0.0 * sp.eye(N)`) |

</details>

---

## Installation & Quickstart

Requires a CUDA toolkit (`nvcc`, compute capability $\ge 7.0$ / `sm_70`), a
C++17/C++20 compiler (`g++` on Linux `x86_64`/`aarch64`, or MSVC `cl.exe` on
Windows), and CUDA-enabled PyTorch.

```bash
# 1. Install Python package (editable)
python -m pip install -e ".[torch,dev]" --no-build-isolation

# 2. Compile libporter.so (or porter.dll on Windows) and stage it into python/porter/
python build.py --install-lib

# 3. Verify pure C ABI + SciPy sparse LU oracle + PyTorch autograd gradcheck
./build/porter_smoke          # Windows: .\build\porter_smoke.exe (add torch\lib & CUDA\bin to PATH)
python examples/02_verify_oracle.py
pytest
```

### Differentiable Physics with PyTorch (`porter.torch`)

```python
import torch
from porter import PortPlan, Solver
from porter.torch import DiagonalCSRMap, port_solve

plan = PortPlan(A0_csr, n, ports)
diag_map = DiagonalCSRMap(plan)
base_values = torch.as_tensor(A0_csr.data, device="cuda", dtype=torch.complex128)

q = torch.zeros(n * n, device="cuda", dtype=torch.float64, requires_grad=True)
with Solver(plan) as solver:
    # Parameterizes A(q) = A0 + diag(q); pass -h2 * q for (-Delta - k0^2 - q).
    U_ports = port_solve(solver, diag_map, base_values, q, port_rhs)
    loss = (U_ports - target).abs().square().sum()
    loss.backward()   # exact machine-precision gradient in q.grad
```

### Self-Contained Multi-Domain Examples

Every example runs in **< 2 seconds on a single CUDA GPU** with **zero external datasets**:

| Example | Domain | Highlights & Verified Accuracy |
|---|---|---|
| [`examples/01_native_c_abi.cpp`](examples/01_native_c_abi.cpp) | C / C++ FFI | Pure C ABI 1 client (`include/porter.h`), zero `libpython` dependency; analytical error $\sim 10^{-19}$ |
| [`examples/02_verify_oracle.py`](examples/02_verify_oracle.py) | Verification | Nonsymmetric complex stencil vs `scipy.sparse.linalg.splu` (safe Graph + forced risky fallback; error $\le 10^{-15}$) |
| [`examples/03_helmholtz_fwi_gn.py`](examples/03_helmholtz_fwi_gn.py) | Wave / FWI | 2D Helmholtz inverse scattering: **one `factor()` + matrix-free Gauss-Newton-CG** (zero refactorization per HvP) + `SciPy L-BFGS-B` |
| [`examples/04_photonic_autograd.py`](examples/04_photonic_autograd.py) | Photonics | 2D TM Maxwell dielectric waveguide splitter optimized end-to-end with `porter.torch.port_solve` + PyTorch `Adam` |
| [`examples/05_quantum_negf.py`](examples/05_quantum_negf.py) | Quantum NEGF | 2D tight-binding Hall bar with Peierls phase & lead self-energies: Landauer-Büttiker $T(E)$ and exact gate sensitivity $\partial T/\partial V_i$ |
| [`examples/06_offdiag_te_and_eit.py`](examples/06_offdiag_te_and_eit.py) | EIT & TE-Maxwell | Full 9-point off-diagonal CSR differentiation (`port_solve_csr`): real SPD variable-conductivity EIT & complex 2D TE-Maxwell / variable-density inversion vs `splu` & FD |

<details>
<summary><strong>Low-Level Python / C ABI API &amp; Software Architecture</strong></summary>

#### API Selection

| Workflow | Recommended Entry Point | Key Notes |
|---|---|---|
| End-to-end first-order inverse design / PyTorch training (diagonal) | `porter.torch.port_solve` / `port_response` + `DiagonalCSRMap` | Exact `.backward()` VJP & `forward_ad` / `torch.func.jvp` Born JVP; guards stateful tapes via `solver.factor_epoch` |
| End-to-end off-diagonal stiffness inverse problems (EIT, TE-Maxwell, FEM) | `porter.torch.port_solve_csr` / `port_response_csr` | Differentiates every entry of the canonical 9-point CSR value vector (`float64` or `complex128`) in reverse & forward AD |
| Matrix-free second-order optimization (Gauss-Newton-CG HvP) | `Solver` + `DerivativeWorkspace` (or `SolverSession`) | `DerivativeWorkspace` / `SolverSession` provide fixed-rank CUDA Graph replay for **diagonal** `reverse()`/`tangent()` (pass `clone=True` to persist outputs); call `solver.reverse_csr()`/`solver.tangent_csr()` directly for full 9-point CSR derivatives |
| Large grids reusing the same sparsity pattern across runs | `porter.native_solver(A_csr, n, ports, cache_dir=...)` | Atomically persists Format-1 integer topology on disk (no numeric data or CUDA pointers stored) |
| Non-Python integration (C / C++ / Fortran / Julia FFI) | `include/porter.h` (`PORTER_ABI_VERSION == 1`) | 20 `extern "C"` symbols; see [`examples/01_native_c_abi.cpp`](examples/01_native_c_abi.cpp) |

#### Low-Level `Solver` & `DerivativeWorkspace`

```python
import torch
from porter import PortPlan, Solver, DerivativeWorkspace

plan = PortPlan(A_csr, n, ports, leaf=12, quantum=8, leaf_layout="short")
with Solver(plan) as solver, DerivativeWorkspace(solver, rank=r) as ws:
    solver.factor(csr_values_gpu)                  # updates solver.G = S_P(A)^{-1} in place
    grad = ws.reverse(left, right, clone=True)     # diagonal VJP (safe Graph / risky exact)
    dS = ws.tangent(direction, clone=True)         # diagonal Born JVP
    grad_csr = solver.reverse_csr(left, right)     # full 9-point CSR VJP (shape: nnz)
    dS_csr = solver.tangent_csr(direction_csr)     # full 9-point CSR JVP
    dG = -(solver.G @ dS @ solver.G)
```

> **Borrowed-buffer contract**: `solver.G` and `DerivativeWorkspace` (`clone=False`
> by default, wrapping diagonal `reverse()`/`tangent()`) return views into
> reusable device buffers overwritten by subsequent calls. Pass `clone=True` /
> `solver.G.clone()` when saving tensors across steps.

#### Standalone C / C++ Linking (Linux)

`include/porter.h` is a pure C99/C11 header with zero `libpython` or LibTorch
header dependencies. `libporter.so` embeds `DT_RPATH` (`--disable-new-dtags`)
for its internal LibTorch/CUDA runtime libraries, so external clients link only
against `-lporter -lcudart`:

```bash
g++ -O2 -std=c++17 my_client.cpp -Iinclude -Lbuild -Wl,-rpath,$PWD/build -lporter -lcudart -o my_client
```

#### Software Data Flow & Paper-to-Code Map

```text
CPU Host (once per sparsity pattern)          CUDA GPU (strict FP64 complex128)
+----------------------------------+          +-----------------------------------------------+
| Canonical 9-pt CSR A0 + ports P  |          | solver.factor(csr_values)                     |
|   `-> PortPlan / native_solver   |--ABI 1-->|  * Bottom-up 4-block frontal & block-Thomas   |
|       (nested dissection +       | (20 C    |  * Retains compact (X, Y) tapes (NO N x P)    |
|        Format-1 disk cache)      | symbols) |  * Outputs exact G = (A^-1)_PP & risk closure |
+----------------------------------+          +-----------+-----------------------+-----------+
                                                          |                       |
                                     +--------------------v---------+   +---------v--------------------+
                                     | reverse / reverse_csr (VJP)  |   | tangent / tangent_csr (JVP)  |
                                     | Diag (N) & 9-pt CSR (nnz)    |   | Exact dS_P in C^(P x P)      |
                                     | Safe dense / Risky low-rank  |   | -> dG = -G @ dS_P @ G        |
                                     +------------------------------+   +------------------------------+
```

| Paper Component | Implementation Files |
|---|---|
| Nested dissection, port retention, short-axis leaf ordering | [`python/porter/plan.py`](python/porter/plan.py), [`python/porter/_metadata.py`](python/porter/_metadata.py) |
| Format-1 lossless affine-RLE symbolic cache | [`src/symbolic_codec.h`](src/symbolic_codec.h), [`python/porter/nativecache.py`](python/porter/nativecache.py) |
| Four-block frontal assembly (`EE/EC/CE/CC`) & reverse scatter | [`src/frontal.cu`](src/frontal.cu), [`src/layout.cu`](src/layout.cu) |
| Whole-leaf shared-memory block-Thomas elimination | [`src/leaf.cu`](src/leaf.cu), [`src/runtime/local_solve.inc`](src/runtime/local_solve.inc) |
| Recursive 2×2 block inversion + small Gauss-Jordan panels ($\le 32$) | [`src/dense_inverse.cu`](src/dense_inverse.cu), [`src/runtime/local_solve.inc`](src/runtime/local_solve.inc) |
| Level-synchronous forward/tangent/hybrid-risk reverse sweeps | [`src/runtime/factor.inc`](src/runtime/factor.inc), [`tangent.inc`](src/runtime/tangent.inc), [`reverse.inc`](src/runtime/reverse.inc), [`src/runtime_metadata.h`](src/runtime_metadata.h) |
| C ABI 1 firewall & optional PyTorch autograd wrapper | [`include/porter.h`](include/porter.h), [`src/runtime/c_api.inc`](src/runtime/c_api.inc), [`python/porter/torch.py`](python/porter/torch.py) |
| USCT Helmholtz 9-point benchmark kernel (paper reproducibility) | [`reproducibility/usct_helmholtz/helmholtz_values.cu`](reproducibility/usct_helmholtz/helmholtz_values.cu) |

</details>

<details>
<summary><strong>Headless Build Options, Troubleshooting FAQ &amp; Roadmap</strong></summary>

#### Headless & Non-Editable Build Notes

- **Docker / HPC login nodes (no GPU attached)**: pass an explicit target architecture, e.g. `python build.py --arch sm_80 --install-lib` (or `--arch sm_90`).
- **Non-editable installs (`pip install .`)**: run `python build.py --install-lib` **before** `pip install .` so the compiled native library is bundled into the installed package.

#### Troubleshooting FAQ

1. **`ValueError: CSR sparsity pattern is missing explicit diagonal entry`**

   `DiagonalCSRMap` requires all $N$ diagonal entries to exist structurally in `A0` (even when initially zero). Construct `A0 = (A0 + 0.0 * sp.eye(n * n, format="csr")).tocsr(); A0.sort_indices()` before building `PortPlan`.

2. **Physical sensor ordering does not match `solver.G` rows/columns**

   `PortPlan` sorts and deduplicates `ports` via `np.unique`. Map back to physical sensor order via `idx = plan.input_port_indices; G_phys = solver.G[idx][:, idx]`.

3. **`RuntimeError: Solver factors were overwritten by a later factor() call before backward()`**

   A single `Solver` holds only its latest factorization's $(X, Y)$ tapes. For multi-frequency losses on one `Solver`, call `.backward()` per frequency before the next `factor()`, pass `refactor_on_mismatch=True` for automatic rematerialization, or keep one `Solver` per concurrent frequency.

4. **`No CUDA GPU detected for --arch auto` or extreme Dirichlet penalty overflows**

   Pass `--arch sm_80` / `--arch sm_90` when compiling on GPU-less nodes. For Dirichlet boundary conditions, eliminate fixed boundary unknowns or use moderate penalty scales ($\le 10^{12}$, avoiding $> 10^{154}$ where leaf $\lvert z \rvert^2$ pivoting overflows FP64).

#### Roadmap

Version `1.0.0` preserves the exact reference implementation analyzed in the
companion manuscript. Planned future releases behind the same `include/porter.h`
ABI 1 boundary will add fused FP64 Tensor Core kernels and barrier-free
asynchronous DAG scheduling as a drop-in high-throughput backend without
breaking user code.

</details>

---

## License & Citation

PORTER is licensed under the **GNU Affero General Public License v3.0 or later
(`AGPL-3.0-or-later`)**; see [LICENSE](LICENSE) and [NOTICE](NOTICE). Academic
and open-source research use is freely permitted under AGPL-3.0; closed-source
commercial use or redistribution requires compliance with AGPL-3.0 or a separate
commercial license from the author (`dalongwu@sjtu.edu.cn`).

If PORTER contributes to your research, please cite the companion paper ([arXiv:2612.07710](https://arxiv.org/abs/2612.07710)) or use [CITATION.cff](CITATION.cff):

```bibtex
@article{wu2026porter,
  title   = {Reverse-Mode Differentiation through Port-Preserving Elimination Trees for Multi-Experiment Inverse Problems},
  author  = {Wu, Dalong},
  journal = {arXiv preprint arXiv:2612.07710},
  year    = {2026},
  doi     = {10.48550/arXiv.2612.07710},
  url     = {https://arxiv.org/abs/2612.07710}
}
```
