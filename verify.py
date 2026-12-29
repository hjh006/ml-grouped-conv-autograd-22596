#!/usr/bin/env python3
"""Self-contained offline verifier for ml-grouped-conv-autograd-22596 (Order #22596 / Bid #87402).

Verifies:
  1. Starter control: 8/8 baseline tests PASS, hidden evaluation FAILS.
  2. Deliberate boundary-violating negative control: 8/8 baseline tests PASS, hidden evaluation FAILS
     with cross-group channel leakage & boundary gradient omission blockers.
  3. Reference solution: 8/8 baseline + 25/25 self-tests + 52/52 hidden cases + dual oracle
     (transposed linear map & central finite differences) + 0 blockers + 100/100 rubric.
  4. Semantic mutation testing: 10/10 = 100% kill rate on tests/mutation.json.
  5. Exports report.json (with commands, sample IDs, expected, actual, first divergence, exit code)
     and conv_map.csv (repo root & evidence/conv_map.csv).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

BENCH_ROOT = Path(__file__).resolve().parent
if str(BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(BENCH_ROOT))

from tests.cases import CASES  # noqa: E402
from tests.oracle import export_conv_map_csv  # noqa: E402
from tests.runner import evaluate_candidate  # noqa: E402


def run_unittest(engine_file: Path, test_file: Path) -> tuple[bool, str, str]:
    cmd_str = f"python3 -m unittest {test_file.name} -v  # engine={engine_file.relative_to(BENCH_ROOT)}"
    with tempfile.TemporaryDirectory(prefix="v22596_") as td:
        tmp = Path(td)
        shutil.copy2(engine_file, tmp / "engine.py")
        shutil.copy2(BENCH_ROOT / "starter" / "sample.json", tmp / "sample.json")
        shutil.copy2(test_file, tmp / test_file.name)
        proc = subprocess.run(
            [sys.executable, "-m", "unittest", test_file.name, "-v"],
            cwd=str(tmp),
            capture_output=True,
            text=True,
        )
        return proc.returncode == 0, proc.stdout + proc.stderr, cmd_str


def evaluate_engine_file(engine_file: Path, mutation_kill_rate: float | None = None) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="eval22596_") as td:
        tdp = Path(td)
        shutil.copy2(engine_file, tdp / "engine.py")
        return evaluate_candidate(tdp, mutation_kill_rate=mutation_kill_rate)


def run_mutations() -> dict[str, Any]:
    spec = json.loads((BENCH_ROOT / "tests" / "mutation.json").read_text(encoding="utf-8"))
    ref_src = (BENCH_ROOT / "solution" / "engine.py").read_text(encoding="utf-8")
    killed = 0
    results: list[dict[str, Any]] = []
    for m in spec["mutants"]:
        mid = m["id"]
        assert m["find"] in ref_src, f"Mutant pattern missing in solution/engine.py: {mid}"
        mutated = ref_src.replace(m["find"], m["replace"], 1)
        assert mutated != ref_src, f"Mutant produced identical source: {mid}"
        with tempfile.TemporaryDirectory(prefix=f"mut_{mid}_") as td:
            tdp = Path(td)
            (tdp / "engine.py").write_text(mutated, encoding="utf-8")
            ev = evaluate_candidate(tdp)
            is_killed = not ev["passed"]
            if is_killed:
                killed += 1
            first_fail = ev["failed_cases"][0] if ev.get("failed_cases") else None
            results.append(
                {
                    "id": mid,
                    "description": m["description"],
                    "killed": is_killed,
                    "cases_passed": ev.get("cases_passed"),
                    "cases_total": ev.get("cases_total"),
                    "blocker_count": ev.get("blocker_count"),
                    "first_failing_sample": None if first_fail is None else first_fail["sample_id"],
                    "first_divergence": None if first_fail is None else first_fail["first_divergence"],
                }
            )
    total = len(spec["mutants"])
    return {"killed": killed, "total": total, "kill_rate": round(killed / total, 4), "mutants": results}


def write_sha256sums() -> int:
    entries: list[str] = []
    for p in sorted(BENCH_ROOT.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(BENCH_ROOT).as_posix()
        if rel == "SHA256SUMS" or "/__pycache__/" in f"/{rel}" or rel.startswith(".git/"):
            continue
        entries.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {rel}")
    (BENCH_ROOT / "SHA256SUMS").write_text("\n".join(entries) + "\n", encoding="utf-8")
    return len(entries)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--candidate", default="")
    ap.add_argument("--write-sums", action="store_true")
    ap.add_argument("--report-out", default="")
    args = ap.parse_args()

    if args.candidate:
        cand_dir = Path(args.candidate).resolve()
        base_ok, _, _ = run_unittest(cand_dir / "engine.py", BENCH_ROOT / "starter" / "test_base.py")
        ev = evaluate_candidate(cand_dir)
        print(json.dumps({"candidate": str(cand_dir), "baseline_passed": base_ok, "evaluation": ev}, indent=2, ensure_ascii=False))
        raise SystemExit(0 if (base_ok and ev["passed"]) else 1)

    if args.all or not args.write_sums:
        commands: list[str] = []

        # 1. Starter control
        st_base_ok, _, cmd1 = run_unittest(BENCH_ROOT / "starter" / "engine.py", BENCH_ROOT / "starter" / "test_base.py")
        commands.append(cmd1)
        st_ev = evaluate_candidate(BENCH_ROOT / "starter")
        commands.append("python3 tests/runner.py --candidate starter")

        # 2. Deliberate boundary-violating negative control
        neg_path = BENCH_ROOT / "tests" / "negative_boundary_engine.py"
        neg_base_ok, _, cmd2 = run_unittest(neg_path, BENCH_ROOT / "starter" / "test_base.py")
        commands.append(cmd2)
        neg_ev = evaluate_engine_file(neg_path)
        commands.append("python3 tests/runner.py --candidate <temp:tests/negative_boundary_engine.py>")

        # 3. Semantic mutation testing (10/10 mutants)
        mut_res = run_mutations()
        commands.append("mutation_gate(tests/mutation.json against solution/engine.py)")

        # 4. Reference solution control
        ref_base_ok, _, cmd3 = run_unittest(BENCH_ROOT / "solution" / "engine.py", BENCH_ROOT / "starter" / "test_base.py")
        commands.append(cmd3)
        ref_self_ok, ref_self_log, cmd4 = run_unittest(
            BENCH_ROOT / "solution" / "engine.py", BENCH_ROOT / "solution" / "test.py"
        )
        commands.append(cmd4)
        ref_ev = evaluate_candidate(BENCH_ROOT / "solution", mutation_kill_rate=mut_res["kill_rate"])
        commands.append("python3 tests/runner.py --candidate solution")

        # 5. Export conv_map.csv (repo root & evidence/conv_map.csv)
        csv_paths = [BENCH_ROOT / "conv_map.csv", BENCH_ROOT / "evidence" / "conv_map.csv"]
        csv_rows = export_conv_map_csv(CASES, csv_paths)
        commands.append("export_conv_map_csv -> conv_map.csv, evidence/conv_map.csv")

        # 6. Optional trial directory (never fabricated)
        trial_info: dict[str, Any] = {"status": "PENDING_REAL_MODEL_RUN"}
        trial_engine = BENCH_ROOT / "trial" / "engine.py"
        if trial_engine.exists():
            t_base_ok, _, _ = run_unittest(trial_engine, BENCH_ROOT / "starter" / "test_base.py")
            t_ev = evaluate_candidate(BENCH_ROOT / "trial", mutation_kill_rate=mut_res["kill_rate"])
            trial_info = {
                "status": "COMPLETED",
                "baseline_8_passed": t_base_ok,
                "hidden_passed": t_ev["passed"],
                "cases_passed": t_ev["cases_passed"],
                "cases_total": t_ev["cases_total"],
                "blocker_count": t_ev["blocker_count"],
                "rubric": t_ev["rubric"],
            }

        overall = (
            st_base_ok
            and (not st_ev["passed"])
            and neg_base_ok
            and (not neg_ev["passed"])
            and ref_base_ok
            and ref_self_ok
            and ref_ev["passed"]
            and (mut_res["killed"] == mut_res["total"] == 10)
            and csv_rows > 0
        )
        exit_code = 0 if overall else 1

        report = {
            "task_id": "ml-grouped-conv-autograd-22596",
            "order_id": 22596,
            "bid_id": 87402,
            "python_version": sys.version.split()[0],
            "overall_passed": overall,
            "exit_code": exit_code,
            "commands": commands,
            "conv_map_csv": {
                "paths": ["conv_map.csv", "evidence/conv_map.csv"],
                "rows": csv_rows,
            },
            "starter_control": {
                "baseline_8_passed": st_base_ok,
                "hidden_passed": st_ev["passed"],
                "cases_passed": st_ev["cases_passed"],
                "cases_total": st_ev["cases_total"],
                "blocker_count": st_ev["blocker_count"],
                "rubric_100": st_ev["rubric"]["weighted_total_100"],
                "first_failure": st_ev["failed_cases"][0] if st_ev["failed_cases"] else None,
            },
            "negative_boundary_control": {
                "source": "tests/negative_boundary_engine.py",
                "baseline_8_passed": neg_base_ok,
                "hidden_passed": neg_ev["passed"],
                "cases_passed": neg_ev["cases_passed"],
                "cases_total": neg_ev["cases_total"],
                "blocker_count": neg_ev["blocker_count"],
                "blockers": neg_ev["blockers"][:10],
                "rubric_100": neg_ev["rubric"]["weighted_total_100"],
                "first_failure": neg_ev["failed_cases"][0] if neg_ev["failed_cases"] else None,
            },
            "reference_control": {
                "baseline_8_passed": ref_base_ok,
                "solution_self_tests_passed": ref_self_ok,
                "hidden_passed": ref_ev["passed"],
                "cases_passed": ref_ev["cases_passed"],
                "cases_total": ref_ev["cases_total"],
                "by_category": ref_ev["by_category"],
                "dual_gradcheck": ref_ev["dual_gradcheck"],
                "blocker_count": ref_ev["blocker_count"],
                "rubric": ref_ev["rubric"],
                "sample_results": [
                    {
                        "sample_id": r["sample_id"],
                        "category": r["category"],
                        "passed": r["passed"],
                        "expected": r["expected"],
                        "actual": r["actual"],
                        "first_divergence": r["first_divergence"],
                    }
                    for r in ref_ev["sample_results"]
                ],
            },
            "mutation_testing": mut_res,
            "blind_trial": trial_info,
        }

        report_json = json.dumps(report, indent=2, ensure_ascii=False)
        (BENCH_ROOT / "report.json").write_text(report_json + "\n", encoding="utf-8")
        if args.report_out:
            out_p = Path(args.report_out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(report_json + "\n", encoding="utf-8")
        print(report_json)
        if not overall:
            if not ref_self_ok:
                print("SELF TEST FAILURE:\n", ref_self_log, file=sys.stderr)
            raise SystemExit(1)

    if args.write_sums:
        n = write_sha256sums()
        print(f"Wrote SHA256SUMS with {n} entries.")


if __name__ == "__main__":
    main()
