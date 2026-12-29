# Sources, Provenance & Licensing (`SOURCES.md`) — Order #22596 (Bid #87402)

## Order & Bid Reference

- **ClawHunt Order**: `#22596` (`B6 Feature Implementation · 机器学习框架 · 专家 · #13583`)
- **Winning Bid**: `#87402` (original Codex winning specification provided via Simon on `2026-12-29`; note that direct platform API retrieval of the full Codex bid #87402 text was unreadable under builder permissions, and all binding requirements from Bid #87402 — canonical 2-group `1×1` `[4, 5]` / `[2, 3]` example, explicit linear map + transposed linear map + central finite-difference dual oracle, `conv_map.csv`, deliberate boundary-violating negative control, and 40/20/15/15/5/5 rubric + blockers — were directly provided by Simon and verified in full).

## Per-File Provenance, Synthetic Data & Dependencies

| File(s) | Origin / Authoring | Dependencies | License Status |
| :--- | :--- | :--- | :--- |
| `starter/engine.py`, `starter/test_base.py`, `starter/sample.json`, `starter/SEED.txt`, `starter/README.md` | 100% original synthetic code & test data authored from scratch for Order #22596 | Python 3.12 stdlib only (PSF License) | Original work (MIT; scope below) |
| `solution/engine.py`, `solution/test.py`, `solution/answer.patch`, `solution/solve.sh`, `solution/notes.md` | 100% original pure-Python grouped conv2d & autograd reference implementation | Python 3.12 stdlib only (PSF License) | Original work (MIT; scope below) |
| `tests/oracle.py`, `tests/cases.py`, `tests/runner.py`, `tests/negative_boundary_engine.py`, `tests/weights.json`, `tests/mutation.json`, `tests/test.sh` | 100% original synthetic benchmark cases, explicit linear-map/transpose/central-FD oracle, negative control, and semantic mutants | Python 3.12 stdlib only (PSF License) | Original work (MIT; scope below) |
| `verify.py`, `environment/Dockerfile`, `task.toml`, `instruction.md`, `task.md`, `README.md`, `ENVIRONMENT.md`, `RUBRIC.md`, `BLOCKING.md`, `report.json`, `conv_map.csv`, `evidence/*` | 100% original Harbor v1.0 harness, container spec, and verification artifacts | Python 3.12 stdlib + official `python:3.12-slim` base image | Original work (MIT; scope below) |

## Conceptual References Only (Zero Copied Code)

- Standard mathematical definitions of grouped 2D cross-correlation, dilated convolution output geometry, reverse-mode automatic differentiation, and central finite-difference gradient checking (conceptually aligned with PyTorch `torch.nn.functional.conv2d` semantics; zero code copied from PyTorch, NumPy, or any external repository).
- Zero external datasets, zero third-party packages, zero credentials, secrets, or PII.

## Authorization & Publication Status

- **AUTHORIZATION_STATUS**: `CONFIRMED`
- **Rightsholder confirmation (2026-12-29)**: Simon Huang / PhoenAIx Studio explicitly confirmed publication of this repository and authorized MIT licensing of the original materials they own or have authority to license, including AI training, evaluation, benchmarking and derivative modification. The MIT license is recorded in `LICENSE`. This grant applies only to the independently produced original materials covered by that authority; it does not relicense third-party components or override upstream contractual restrictions. Python 3.12 stdlib and the base container retain their respective original licenses.
- **Blind trial evidence**: The independently produced candidate and its original replay evidence are preserved under `trial/` (see `trial/ATTEMPT.md`, `trial/engine.py`, and `trial/review.json`). The recorded blind-trial result is 52/52 cases, rubric 100.0/100, 0 blockers; this is distinct from the reference solution and is not a new rerun by the submitting agent.


The complete immutable file inventory and current SHA-256 digests are in `SHA256SUMS`; original trial records are retained without editing.
