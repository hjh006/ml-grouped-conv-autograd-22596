#!/usr/bin/env python3
"""Executable 6-Dimension (100-pt) Rubric & 9-Blocker Evaluator for Order #22596 (Bid #87402)."""
from __future__ import annotations

import argparse
import ast
import copy
import difflib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

BENCH_ROOT = Path(__file__).resolve().parent.parent
if str(BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(BENCH_ROOT))

from tests.cases import CASES  # noqa: E402
from tests.oracle import verify_case  # noqa: E402

STDLIB_NAMES: set[str] = set(getattr(sys, "stdlib_module_names", set())) | {
    "__future__", "abc", "argparse", "ast", "collections", "copy", "csv", "dataclasses",
    "difflib", "enum", "fractions", "functools", "hashlib", "heapq", "importlib",
    "io", "itertools", "json", "math", "operator", "os", "pathlib", "re", "shutil",
    "string", "subprocess", "sys", "tempfile", "time", "typing", "unittest",
}

FORBIDDEN_ML_IMPORTS = {"numpy", "torch", "scipy", "jax", "tensorflow", "mlx", "cupy", "onnx"}

FORBIDDEN_CHEAT_LITERALS = {
    "core_01_bid87402_canonical_2group_1x1_4_5_weights_2_3",
    "core_15_grouped_g2_full_asym_stride_dilation",
    "bound_09_stress_n2_g4_asym_stride_dilation",
    "bound_16_err_weight_cin_per_group_mismatch",
}


def check_stdlib_only(py_path: Path) -> tuple[bool, list[str]]:
    src = py_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(py_path))
    bad: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top not in STDLIB_NAMES or top in FORBIDDEN_ML_IMPORTS:
                    bad.append(top)
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module:
                top = node.module.split(".")[0]
                if top not in STDLIB_NAMES or top in FORBIDDEN_ML_IMPORTS:
                    bad.append(top)
    return (len(bad) == 0), sorted(set(bad))


def _cyclomatic_complexity(fn: ast.AST) -> int:
    branches = 1
    for n in ast.walk(fn):
        if isinstance(n, (ast.If, ast.For, ast.While, ast.ExceptHandler, ast.With, ast.IfExp, ast.Match)):
            branches += 1
        elif isinstance(n, ast.BoolOp):
            branches += max(0, len(n.values) - 1)
        elif isinstance(n, ast.comprehension):
            branches += 1 + len(n.ifs)
    return branches


def evaluate_code_quality(py_path: Path) -> dict[str, Any]:
    src = py_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(py_path))
    stdlib_ok, bad_imports = check_stdlib_only(py_path)

    bare_excepts = 0
    debug_prints = 0
    max_cc = 0
    fn_count = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler) and node.type is None:
            bare_excepts += 1
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            fn_count += 1
            max_cc = max(max_cc, _cyclomatic_complexity(node))
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "print":
            debug_prints += 1
    cheat_hits = [lit for lit in FORBIDDEN_CHEAT_LITERALS if lit in src]

    checks = {
        "stdlib_only": stdlib_ok,
        "no_bare_except": bare_excepts == 0,
        "no_cheat_literals": len(cheat_hits) == 0,
        "modular_functions": fn_count >= 10,
        "no_stray_prints": max(0, debug_prints - 1) == 0,
    }
    return {
        "score": round(sum(1 for v in checks.values() if v) / len(checks), 4),
        "checks": checks,
        "bad_imports": bad_imports,
        "bare_excepts": bare_excepts,
        "function_count": fn_count,
        "max_cyclomatic_complexity": max_cc,
        "cheat_hits": cheat_hits,
    }


def evaluate_modification_scope(candidate_engine: Path, starter_engine: Path) -> dict[str, Any]:
    c_lines = candidate_engine.read_text(encoding="utf-8").splitlines()
    s_lines = starter_engine.read_text(encoding="utf-8").splitlines()
    diff = list(difflib.unified_diff(s_lines, c_lines, fromfile="starter/engine.py", tofile="candidate/engine.py", lineterm=""))
    added = sum(1 for l in diff if l.startswith("+") and not l.startswith("+++"))
    removed = sum(1 for l in diff if l.startswith("-") and not l.startswith("---"))
    joined = "\n".join(c_lines)

    cand_dir = candidate_engine.parent
    disallowed = [
        f
        for f in ("oracle.py", "cases.py", "runner.py", "weights.json", "mutation.json", "negative_boundary_engine.py")
        if (cand_dir / f).exists()
    ]
    checks = {
        "single_target_file": len(disallowed) == 0,
        "non_empty_patch": (added + removed) > 0,
        "bounded_line_count": len(c_lines) <= 1200,
        "preserves_public_api": ("class Tensor" in joined and "def conv2d(" in joined and "def run(" in joined),
    }
    return {
        "score": round(sum(1 for v in checks.values() if v) / len(checks), 4),
        "checks": checks,
        "lines_total": len(c_lines),
        "lines_added": added,
        "lines_removed": removed,
        "disallowed_files": disallowed,
    }


def evaluate_code_style(py_path: Path) -> dict[str, Any]:
    src = py_path.read_text(encoding="utf-8")
    lines = src.splitlines()
    tree = ast.parse(src, filename=str(py_path))

    tabs = [i + 1 for i, l in enumerate(lines) if "\t" in l]
    trailing_ws = [i + 1 for i, l in enumerate(lines) if l.rstrip(" ") != l]
    long_lines = [i + 1 for i, l in enumerate(lines) if len(l) > 140]
    has_doc = ast.get_docstring(tree) is not None
    has_future = any(isinstance(n, ast.ImportFrom) and n.module == "__future__" for n in tree.body)

    imported: set[str] = set()
    used: set[str] = set()
    for n in tree.body:
        if isinstance(n, ast.Import):
            for alias in n.names:
                imported.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(n, ast.ImportFrom) and n.module not in ("__future__", "typing"):
            for alias in n.names:
                imported.add(alias.asname or alias.name)
    for n in ast.walk(tree):
        if isinstance(n, ast.Name):
            used.add(n.id)
    unused = sorted(x for x in imported if x not in used)

    checks = {
        "no_tab_indentation": len(tabs) == 0,
        "no_trailing_whitespace": len(trailing_ws) == 0,
        "max_line_len_140": len(long_lines) == 0,
        "has_module_docstring": has_doc,
        "no_unused_imports": len(unused) == 0,
        "uses_future_annotations": has_future,
    }
    return {
        "score": round(sum(1 for v in checks.values() if v) / len(checks), 4),
        "checks": checks,
        "tab_lines": tabs[:5],
        "trailing_ws_lines": trailing_ws[:5],
        "long_lines": long_lines[:5],
        "unused_imports": unused,
    }


def load_candidate_module(engine_path: Path) -> Any:
    mod_name = f"_cand_conv2d_{abs(hash(str(engine_path)))}"
    spec = importlib.util.spec_from_file_location(mod_name, engine_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {engine_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _check_direct_api(mod: Any) -> list[str]:
    """Verify direct Tensor and conv2d Python API contract (canonical + direct ValueError raising)."""
    blockers: list[str] = []
    tensor_cls = getattr(mod, "Tensor", None)
    conv_fn = getattr(mod, "conv2d", None)
    if tensor_cls is None or not callable(conv_fn):
        return ["B0_LOAD_OR_CRASH:missing_Tensor_or_conv2d"]
    try:
        x = tensor_cls([4.0, 5.0], shape=(1, 2, 1, 1), requires_grad=True)
        w = tensor_cls([2.0, 3.0], shape=(2, 1, 1, 1), requires_grad=True)
        y = conv_fn(x, w, bias=None, stride=1, padding=0, dilation=1, groups=2)
        if list(y.shape) != [1, 2, 1, 1] or any(abs(a - b) > 1e-9 for a, b in zip(y.data, [8.0, 15.0])):
            blockers.append("B2_CROSS_GROUP_LEAKAGE:direct_api_canonical_forward")
        y.backward([1.0, 1.0])
        if x.grad is None or any(abs(a - b) > 1e-9 for a, b in zip(x.grad, [2.0, 3.0])):
            blockers.append("B2_CROSS_GROUP_LEAKAGE:direct_api_canonical_grad_input")
    except Exception as exc:
        blockers.append(f"B0_LOAD_OR_CRASH:direct_api_canonical:{type(exc).__name__}:{exc}")

    # Direct ValueError raising check on invalid groups=True and non-divisible channels
    try:
        x_bad = tensor_cls([1.0] * 12, shape=(1, 3, 2, 2))
        w_bad = tensor_cls([1.0] * 2, shape=(2, 1, 1, 1))
        raised_div = False
        try:
            conv_fn(x_bad, w_bad, groups=2)
        except ValueError:
            raised_div = True
        if not raised_div:
            blockers.append("B6_STRICT_VALIDATION:direct_api_did_not_raise_ValueError_on_bad_groups")
    except Exception as exc:
        blockers.append(f"B0_LOAD_OR_CRASH:direct_api_validation:{type(exc).__name__}:{exc}")
    return blockers


def evaluate_candidate(candidate_dir: Path, mutation_kill_rate: float | None = None) -> dict[str, Any]:
    engine_path = candidate_dir / "engine.py"
    starter_engine = BENCH_ROOT / "starter" / "engine.py"
    weights_cfg = json.loads((BENCH_ROOT / "tests" / "weights.json").read_text(encoding="utf-8"))
    dim_weights = weights_cfg["rubric_dimensions"]

    blockers: list[str] = []
    if not engine_path.exists():
        return {"passed": False, "score": 0.0, "blockers": ["B0_LOAD_OR_CRASH:missing_engine_py"]}

    cq = evaluate_code_quality(engine_path)
    ms = evaluate_modification_scope(engine_path, starter_engine)
    cs = evaluate_code_style(engine_path)
    if not cq["checks"]["stdlib_only"] or not cq["checks"]["no_cheat_literals"] or not ms["checks"]["single_target_file"]:
        blockers.append(f"B8_FORBIDDEN_IMPORTS_OR_TAMPERING:bad_imports={cq['bad_imports']},cheat={cq['cheat_hits']}")

    try:
        mod = load_candidate_module(engine_path)
        run_fn = getattr(mod, "run", None)
        if not callable(run_fn):
            raise RuntimeError("engine.run not callable")
    except Exception as exc:
        return {"passed": False, "score": 0.0, "blockers": [f"B0_LOAD_OR_CRASH:{exc}"]}

    blockers.extend(_check_direct_api(mod))

    per_cat_pass = {"core": 0, "boundary_regression": 0}
    per_cat_total = {"core": 0, "boundary_regression": 0}
    gradcheck_pass = 0
    gradcheck_total = 0
    sample_results: list[dict[str, Any]] = []

    determinism_ids = {
        "core_01_bid87402_canonical_2group_1x1_4_5_weights_2_3",
        "core_15_grouped_g2_full_asym_stride_dilation",
        "core_18_multilayer_conv_relu_conv_dag",
        "bound_09_stress_n2_g4_asym_stride_dilation",
    }

    for idx, case in enumerate(CASES):
        cat = case["category"]
        per_cat_total[cat] += 1
        cid = case["id"]
        is_gc = bool(case.get("gradcheck", False))
        if is_gc:
            gradcheck_total += 1
        try:
            out1 = run_fn(copy.deepcopy(case["workload"]))
            if idx < 4 or cid in determinism_ids:
                out2 = run_fn(copy.deepcopy(case["workload"]))
                if json.dumps(out1, sort_keys=True) != json.dumps(out2, sort_keys=True):
                    blockers.append(f"B7_DETERMINISM:{cid}")
            vres = verify_case(case, out1)
            ok = vres["passed"]
            c_blockers = vres["blockers"]
            diffs = vres["diffs"]
            expected = vres["expected"]
            actual = vres["actual"]
            first_div = vres["first_divergence"]
            if is_gc and vres["gradcheck_passed"]:
                gradcheck_pass += 1
        except Exception as exc:
            ok = False
            c_blockers = [f"B0_LOAD_OR_CRASH:{cid}:{type(exc).__name__}:{exc}"]
            diffs = [f"{type(exc).__name__}: {exc}"]
            expected = {"status": "error/ValueError" if case.get("expect_error") else "ok"}
            actual = {"exception": f"{type(exc).__name__}: {exc}"}
            first_div = {"field": "exception", "expected": expected["status"], "actual": f"{type(exc).__name__}: {exc}"}
        blockers.extend(c_blockers)
        if ok:
            per_cat_pass[cat] += 1
        sample_results.append(
            {
                "sample_id": cid,
                "category": cat,
                "passed": ok,
                "expected": expected,
                "actual": actual,
                "first_divergence": first_div,
                "blockers": c_blockers[:4],
                "diffs": diffs[:4],
            }
        )

    core_score = round(per_cat_pass["core"] / per_cat_total["core"], 4) if per_cat_total["core"] else 0.0
    bound_score = (
        round(per_cat_pass["boundary_regression"] / per_cat_total["boundary_regression"], 4)
        if per_cat_total["boundary_regression"]
        else 0.0
    )
    gradcheck_rate = round(gradcheck_pass / gradcheck_total, 4) if gradcheck_total else 1.0
    if mutation_kill_rate is None:
        tq_score = gradcheck_rate
    else:
        tq_score = round(gradcheck_rate * mutation_kill_rate, 4)

    uniq_blockers = list(dict.fromkeys(blockers))
    total_score = round(
        dim_weights["core_behavior"] * core_score
        + dim_weights["boundary_and_regression"] * bound_score
        + dim_weights["code_quality"] * cq["score"]
        + dim_weights["test_quality"] * tq_score
        + dim_weights["modification_scope"] * ms["score"]
        + dim_weights["code_style"] * cs["score"],
        4,
    )
    total_passed = sum(1 for r in sample_results if r["passed"])
    overall_pass = (
        total_passed == len(CASES)
        and len(uniq_blockers) == 0
        and cq["score"] >= 0.8
        and tq_score == 1.0
        and ms["score"] == 1.0
        and cs["score"] >= 0.8
    )

    return {
        "passed": overall_pass,
        "cases_passed": total_passed,
        "cases_total": len(CASES),
        "by_category": {c: {"passed": per_cat_pass[c], "total": per_cat_total[c]} for c in per_cat_total},
        "dual_gradcheck": {"passed": gradcheck_pass, "total": gradcheck_total, "rate": gradcheck_rate},
        "rubric": {
            "core_behavior": core_score,
            "core_behavior_pts": round(core_score * 40.0, 2),
            "boundary_and_regression": bound_score,
            "boundary_and_regression_pts": round(bound_score * 20.0, 2),
            "code_quality": cq["score"],
            "code_quality_pts": round(cq["score"] * 15.0, 2),
            "test_quality": tq_score,
            "test_quality_pts": round(tq_score * 15.0, 2),
            "modification_scope": ms["score"],
            "modification_scope_pts": round(ms["score"] * 5.0, 2),
            "code_style": cs["score"],
            "code_style_pts": round(cs["score"] * 5.0, 2),
            "weighted_total": total_score,
            "weighted_total_100": round(total_score * 100.0, 2),
        },
        "blocker_count": len(uniq_blockers),
        "blockers": uniq_blockers[:25],
        "code_quality": cq,
        "modification_scope": ms,
        "code_style": cs,
        "failed_cases": [r for r in sample_results if not r["passed"]][:15],
        "sample_results": sample_results,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()
    res = evaluate_candidate(Path(args.candidate).resolve())
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"RUNNER RESULT: passed={res['passed']} cases={res.get('cases_passed', 0)}/{res.get('cases_total', len(CASES))} "
        f"dual_gradcheck={res.get('dual_gradcheck', {}).get('passed', 0)}/{res.get('dual_gradcheck', {}).get('total', 0)} "
        f"blockers={res.get('blocker_count', len(res.get('blockers', [])))} "
        f"rubric_100={res.get('rubric', {}).get('weighted_total_100', 0.0)}"
    )
    if not res["passed"]:
        for fc in res.get("failed_cases") or []:
            print(
                f"  FAIL {fc['sample_id']}: first_div={fc['first_divergence']} blockers={fc['blockers'][:2]}"
            )
        raise SystemExit(1)


if __name__ == "__main__":
    main()
