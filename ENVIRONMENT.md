# Environment & Reproducibility (`ENVIRONMENT.md`) — Order #22596

- **Runtime**: Python `3.12` (verified on Ubuntu 24.04 host Python `3.12` and offline `python:3.12-slim` Docker container).
- **Dependencies**: Python 3.12 standard library only (`stdlib_only = true`, `network = false`). Zero third-party ML libraries (`numpy`, `torch`, `scipy`, etc.).
- **Offline Harbor Docker Verification**:
  ```bash
  docker build -t b6-22596:latest -f environment/Dockerfile .
  docker run --rm --network=none -v "$PWD:/bench:ro" b6-22596:latest \
    bash -c "mkdir -p /logs/verifier && bash /bench/tests/test.sh /workspace"
  docker run --rm --network=none -v "$PWD:/bench:ro" b6-22596:latest \
    bash -c "mkdir -p /logs/verifier && bash /bench/solution/solve.sh && bash /bench/tests/test.sh /workspace && cat /logs/verifier/reward.txt"
  ```
- **Direct Linux Host Verification**:
  ```bash
  python3 verify.py --all --report-out evidence/report.json
  sha256sum -c SHA256SUMS
  ```
