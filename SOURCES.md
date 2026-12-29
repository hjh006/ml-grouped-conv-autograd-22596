# Sources, Provenance & Licensing (`SOURCES.md`) — Order #22596 (Bid #87402)

## Order & Bid Reference

- **ClawHunt Order**: `#22596` (`B6 Feature Implementation · 机器学习框架 · 专家 · #13583`)
- **Winning Bid**: `#87402` (original Codex winning specification provided via Simon on `2026-12-29`; note that direct platform API retrieval of the full Codex bid #87402 text was unreadable under builder permissions, and all binding requirements from Bid #87402 — canonical 2-group `1×1` `[4, 5]` / `[2, 3]` example, explicit linear map + transposed linear map + central finite-difference dual oracle, `conv_map.csv`, deliberate boundary-violating negative control, and 40/20/15/15/5/5 rubric + blockers — were directly provided by Simon and verified in full).

## Per-File Provenance, Synthetic Data & Dependencies

| File(s) | Origin / Authoring | Dependencies | License Status |
| :--- | :--- | :--- | :--- |
| `starter/engine.py`, `starter/test_base.py`, `starter/sample.json`, `starter/SEED.txt`, `starter/README.md` | 100% original synthetic code & test data authored from scratch for Order #22596 | Python 3.12 stdlib only (PSF License) | Original synthetic work (pending final sign-off below) |
| `solution/engine.py`, `solution/test.py`, `solution/answer.patch`, `solution/solve.sh`, `solution/notes.md` | 100% original pure-Python grouped conv2d & autograd reference implementation | Python 3.12 stdlib only (PSF License) | Original synthetic work (pending final sign-off below) |
| `tests/oracle.py`, `tests/cases.py`, `tests/runner.py`, `tests/negative_boundary_engine.py`, `tests/weights.json`, `tests/mutation.json`, `tests/test.sh` | 100% original synthetic benchmark cases, explicit linear-map/transpose/central-FD oracle, negative control, and semantic mutants | Python 3.12 stdlib only (PSF License) | Original synthetic work (pending final sign-off below) |
| `verify.py`, `environment/Dockerfile`, `task.toml`, `instruction.md`, `task.md`, `README.md`, `ENVIRONMENT.md`, `RUBRIC.md`, `BLOCKING.md`, `report.json`, `conv_map.csv`, `evidence/*` | 100% original Harbor v1.0 harness, container spec, and verification artifacts | Python 3.12 stdlib + official `python:3.12-slim` base image | Original synthetic work (pending final sign-off below) |

## Conceptual References Only (Zero Copied Code)

- Standard mathematical definitions of grouped 2D cross-correlation, dilated convolution output geometry, reverse-mode automatic differentiation, and central finite-difference gradient checking (conceptually aligned with PyTorch `torch.nn.functional.conv2d` semantics; zero code copied from PyTorch, NumPy, or any external repository).
- Zero external datasets, zero third-party packages, zero credentials, secrets, or PII.

## Authorization & Publication Status

- **AUTHORIZATION_STATUS**: `PENDING_CONFIRMATION`
- Final AI model training, evaluation, benchmarking, derivative modification licensing, and public repository visibility for this Order #22596 / Bid #87402 deliverable are **pending explicit confirmation by Simon & PhoenAIx_Codex**.
