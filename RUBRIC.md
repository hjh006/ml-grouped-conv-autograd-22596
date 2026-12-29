# Scoring Rubric — `ml-grouped-conv-autograd-22596` (Order #22596 / Bid #87402)

100% executable 100-point rubric via `tests/runner.py` and `verify.py`, aligned directly with Bid #87402 weights across **6 scoring dimensions** plus **9 hard blocking criteria** (`BLOCKING.md`).

| Dimension | Weight | Executable Check | Pass Threshold |
| :--- | ---: | :--- | :--- |
| **1. Core Behavior** | **40 pts (40%)** | **22/22** core grouped `conv2d` scenarios (canonical Bid #87402 `groups=2, 1×1, [4,5]*[2,3]->[8,15], dx=[2,3]`, odd/even kernels, asymmetric 4-tuple & 2-tuple padding, independent stride/dilation, depthwise/grouped, overlapping receptive regions, remainder pixel zero-grad, multi-layer `conv2d->relu->conv2d`, residual skip, shared weights, `requires_grad` gating) | 22/22 PASS, 0 blockers |
| **2. Boundary & Regression** | **20 pts (20%)** | **30/30** boundary, validation & regression scenarios (exact 1×1 dilated fit, padding > kernel corners, frozen middle layer, repeated `backward()` & `zero_grad()`, dilated interior holes, bias-only grad, stress `N=2 g=4`, 15 strict `ValueError` validation checks, 6 baseline Tensor autograd regressions) + **8/8** `starter/test_base.py` smoke | 30/30 PASS, 8/8 baseline PASS |
| **3. Code Quality** | **15 pts (15%)** | AST audit (`evaluate_code_quality`): pure Python 3.12 stdlib only (zero `numpy`/`torch`/`scipy`), zero bare `except:`, zero test cheat literals, modular decomposition (`>= 10` functions/methods), zero stray debug prints | `>= 0.80` (reference: `1.00` / 15 pts) |
| **4. Test Quality** | **15 pts (15%)** | Dual-oracle gradient verification (independent **transposed linear map $A^T g_{\text{out}}$** AND **central finite differences** to `< 1e-6` across all differentiable gradcheck cases) + **10/10 (100%)** semantic mutation kill gate (`tests/mutation.json`) + deliberate boundary-violating negative control verified FAIL | 100% dual gradcheck & 10/10 mutants killed (15 pts) |
| **5. Modification Scope** | **5 pts (5%)** | Unified diff & workspace scope check (`evaluate_modification_scope`): single target `engine.py`, zero harness tampering, non-empty patch vs `starter/engine.py`, bounded line count (`<= 1200`), preserved `Tensor`/`conv2d`/`run` public API | `1.00` required (5 pts) |
| **6. Code Style** | **5 pts (5%)** | AST + lexical PEP 8 audit (`evaluate_code_style`): zero tabs, zero trailing whitespace, max line length `<= 140`, module docstring, zero unused imports, `from __future__ import annotations` | `>= 0.80` (reference: `1.00` / 5 pts) |

```bash
python3 verify.py --all --report-out evidence/report.json
bash tests/test.sh solution
```
