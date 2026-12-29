#!/usr/bin/env python3
"""Independent Reference Oracle for Order #22596 (Bid #87402): Grouped 2D Convolution Autograd.

Uses an explicit sparse linear operator A (y = A x + b) for forward evaluation,
the exact algebraic transpose A^T (dx = A^T g_out) plus bilinear adjoint for analytic
gradients, AND central finite differences (L(theta+eps) - L(theta-eps)) / (2*eps)
for dual cross-verification of input and parameter gradients.
"""
from __future__ import annotations

import copy
import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence


ATOL_ANALYTIC = 1e-8
RTOL_ANALYTIC = 1e-6
ATOL_FD = 1e-6
RTOL_FD = 1e-6
FD_EPS = 1e-6


@dataclass(frozen=True)
class LinearMapEntry:
    out_idx: int
    in_idx: int
    w_idx: int
    n: int
    g: int
    co: int
    ci: int
    oh: int
    ow: int
    ih: int
    iw: int
    kh: int
    kw: int
    weight_val: float


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _clean(v: float) -> float:
    return 0.0 if v == 0.0 else float(v)


def _numel(shape: Sequence[int]) -> int:
    acc = 1
    for d in shape:
        acc *= d
    return acc


def _flatten(data: Any) -> tuple[list[float], tuple[int, ...]]:
    if isinstance(data, (int, float)) and not isinstance(data, bool):
        return [_clean(float(data))], ()
    if not isinstance(data, (list, tuple)):
        raise ValueError(f"Unsupported data type: {type(data).__name__}")
    if len(data) == 0:
        return [], (0,)
    f0, s0 = _flatten(data[0])
    out = list(f0)
    for item in data[1:]:
        fi, si = _flatten(item)
        if si != s0:
            raise ValueError("Ragged data")
        out.extend(fi)
    return out, (len(data),) + s0


def _norm_pair(val: Any, name: str) -> tuple[int, int]:
    if _is_int(val):
        a, b = val, val
    elif isinstance(val, (tuple, list)) and len(val) == 2 and all(_is_int(x) for x in val):
        a, b = val[0], val[1]
    else:
        raise ValueError(f"Invalid {name}: {val!r}")
    if a < 1 or b < 1:
        raise ValueError(f"{name} must be >= 1")
    return a, b


def _norm_pad(val: Any) -> tuple[int, int, int, int]:
    if _is_int(val):
        p = (val, val, val, val)
    elif isinstance(val, (tuple, list)) and len(val) == 2 and all(_is_int(x) for x in val):
        p = (val[0], val[0], val[1], val[1])
    elif isinstance(val, (tuple, list)) and len(val) == 4 and all(_is_int(x) for x in val):
        p = (val[0], val[1], val[2], val[3])
    else:
        raise ValueError(f"Invalid padding: {val!r}")
    if any(x < 0 for x in p):
        raise ValueError(f"Negative padding: {p}")
    return p


def build_conv2d_linear_map(
    x_shape: tuple[int, ...],
    w_shape: tuple[int, ...],
    w_data: list[float],
    bias_shape: tuple[int, ...] | None,
    stride: Any = 1,
    padding: Any = 0,
    dilation: Any = 1,
    groups: Any = 1,
) -> tuple[tuple[int, int, int, int], list[LinearMapEntry]]:
    """Validate conv2d args independently and construct explicit sparse linear map A."""
    if len(x_shape) != 4:
        raise ValueError(f"x must be 4D, got {x_shape}")
    if len(w_shape) != 4:
        raise ValueError(f"weight must be 4D, got {w_shape}")
    if bias_shape is not None and len(bias_shape) != 1:
        raise ValueError(f"bias must be 1D, got {bias_shape}")

    n_b, c_in, h_in, w_in = x_shape
    c_out, c_in_w, k_h, k_w = w_shape
    if min(n_b, c_in, h_in, w_in, c_out, c_in_w, k_h, k_w) <= 0:
        raise ValueError("Dimensions must be strictly positive")
    if not _is_int(groups) or groups < 1:
        raise ValueError(f"Invalid groups: {groups!r}")

    s_h, s_w = _norm_pair(stride, "stride")
    d_h, d_w = _norm_pair(dilation, "dilation")
    pt, pb, pl, pr = _norm_pad(padding)

    if c_in % groups != 0 or c_out % groups != 0:
        raise ValueError("C_in and C_out must be divisible by groups")
    c_in_g = c_in // groups
    c_out_g = c_out // groups
    if c_in_w != c_in_g:
        raise ValueError("weight.shape[1] != C_in // groups")
    if bias_shape is not None and bias_shape[0] != c_out:
        raise ValueError("bias.shape[0] != C_out")

    eff_kh = d_h * (k_h - 1) + 1
    eff_kw = d_w * (k_w - 1) + 1
    pad_h = h_in + pt + pb
    pad_w = w_in + pl + pr
    if pad_h < eff_kh or pad_w < eff_kw:
        raise ValueError("Effective kernel exceeds padded input")

    h_out = (pad_h - eff_kh) // s_h + 1
    w_out = (pad_w - eff_kw) // s_w + 1
    if h_out <= 0 or w_out <= 0:
        raise ValueError("Non-positive output spatial dimensions")

    entries: list[LinearMapEntry] = []
    for n in range(n_b):
        for g in range(groups):
            for co_l in range(c_out_g):
                co = g * c_out_g + co_l
                for oh in range(h_out):
                    for ow in range(w_out):
                        out_idx = ((n * c_out + co) * h_out + oh) * w_out + ow
                        for ci_l in range(c_in_g):
                            ci = g * c_in_g + ci_l
                            for kh in range(k_h):
                                ih = oh * s_h - pt + kh * d_h
                                if ih < 0 or ih >= h_in:
                                    continue
                                for kw in range(k_w):
                                    iw = ow * s_w - pl + kw * d_w
                                    if iw < 0 or iw >= w_in:
                                        continue
                                    in_idx = ((n * c_in + ci) * h_in + ih) * w_in + iw
                                    w_idx = ((co * c_in_g + ci_l) * k_h + kh) * k_w + kw
                                    entries.append(
                                        LinearMapEntry(
                                            out_idx=out_idx,
                                            in_idx=in_idx,
                                            w_idx=w_idx,
                                            n=n,
                                            g=g,
                                            co=co,
                                            ci=ci,
                                            oh=oh,
                                            ow=ow,
                                            ih=ih,
                                            iw=iw,
                                            kh=kh,
                                            kw=kw,
                                            weight_val=w_data[w_idx],
                                        )
                                    )
    return (n_b, c_out, h_out, w_out), entries


class _RefNode:
    def __init__(
        self,
        data: list[float],
        shape: tuple[int, ...],
        requires_grad: bool = False,
        parents: tuple[_RefNode, ...] = (),
        bwd_fn: Any = None,
    ) -> None:
        self.data = data
        self.shape = shape
        self.requires_grad = requires_grad
        self.grad: list[float] | None = None
        self.parents = parents if requires_grad else ()
        self.bwd_fn = bwd_fn if requires_grad else None

    def zero_grad(self) -> None:
        self.grad = None


def _ref_conv2d(
    x: _RefNode,
    w: _RefNode,
    b: _RefNode | None,
    stride: Any,
    padding: Any,
    dilation: Any,
    groups: Any,
) -> tuple[_RefNode, list[LinearMapEntry]]:
    """Forward via explicit linear mapping y = A x + b; backward via transpose A^T g_out."""
    out_shape, entries = build_conv2d_linear_map(
        x.shape,
        w.shape,
        w.data,
        None if b is None else b.shape,
        stride=stride,
        padding=padding,
        dilation=dilation,
        groups=groups,
    )
    n_b, c_out, h_out, w_out = out_shape
    y_data = [0.0] * _numel(out_shape)
    if b is not None:
        for n in range(n_b):
            for co in range(c_out):
                bv = b.data[co]
                base = (n * c_out + co) * h_out * w_out
                for pos in range(h_out * w_out):
                    y_data[base + pos] = bv
    for e in entries:
        y_data[e.out_idx] += e.weight_val * x.data[e.in_idx]
    y_data = [_clean(v) for v in y_data]

    req = x.requires_grad or w.requires_grad or (b is not None and b.requires_grad)
    parents: tuple[_RefNode, ...] = (x, w, b) if b is not None else (x, w)

    def _bwd(g_out: list[float]) -> list[tuple[_RefNode, list[float] | None]]:
        dx = [0.0] * len(x.data) if x.requires_grad else None
        dw = [0.0] * len(w.data) if w.requires_grad else None
        db = [0.0] * c_out if (b is not None and b.requires_grad) else None
        for e in entries:
            go = g_out[e.out_idx]
            if dx is not None:
                dx[e.in_idx] += e.weight_val * go
            if dw is not None:
                dw[e.w_idx] += x.data[e.in_idx] * go
        if db is not None:
            for n in range(n_b):
                for co in range(c_out):
                    base = (n * c_out + co) * h_out * w_out
                    db[co] += sum(g_out[base : base + h_out * w_out])
        res: list[tuple[_RefNode, list[float] | None]] = [(x, dx), (w, dw)]
        if b is not None:
            res.append((b, db))
        return res

    return _RefNode(y_data, out_shape, requires_grad=req, parents=parents, bwd_fn=_bwd), entries


def _ref_binary(lhs: _RefNode, rhs: _RefNode, op: str) -> _RefNode:
    req = lhs.requires_grad or rhs.requires_grad
    if op == "sub":
        neg_rhs = _ref_binary(rhs, _RefNode([-1.0], (), False), "mul")
        return _ref_binary(lhs, neg_rhs, "add")

    if lhs.shape == rhs.shape:
        if op == "add":
            out = [_clean(a + b) for a, b in zip(lhs.data, rhs.data)]
            bwd = lambda g: [(lhs, list(g) if lhs.requires_grad else None), (rhs, list(g) if rhs.requires_grad else None)]
        else:
            out = [_clean(a * b) for a, b in zip(lhs.data, rhs.data)]
            bwd = lambda g: [
                (lhs, [gi * b for gi, b in zip(g, rhs.data)] if lhs.requires_grad else None),
                (rhs, [gi * a for gi, a in zip(g, lhs.data)] if rhs.requires_grad else None),
            ]
        return _RefNode(out, lhs.shape, req, (lhs, rhs), bwd)

    if len(rhs.data) == 1:
        sv = rhs.data[0]
        if op == "add":
            out = [_clean(a + sv) for a in lhs.data]
            bwd = lambda g: [(lhs, list(g) if lhs.requires_grad else None), (rhs, [sum(g)] if rhs.requires_grad else None)]
        else:
            out = [_clean(a * sv) for a in lhs.data]
            bwd = lambda g: [
                (lhs, [gi * sv for gi in g] if lhs.requires_grad else None),
                (rhs, [sum(gi * a for gi, a in zip(g, lhs.data))] if rhs.requires_grad else None),
            ]
        return _RefNode(out, lhs.shape, req, (lhs, rhs), bwd)

    if len(lhs.data) == 1:
        sv = lhs.data[0]
        if op == "add":
            out = [_clean(sv + b) for b in rhs.data]
            bwd = lambda g: [(lhs, [sum(g)] if lhs.requires_grad else None), (rhs, list(g) if rhs.requires_grad else None)]
        else:
            out = [_clean(sv * b) for b in rhs.data]
            bwd = lambda g: [
                (lhs, [sum(gi * b for gi, b in zip(g, rhs.data))] if lhs.requires_grad else None),
                (rhs, [gi * sv for gi in g] if rhs.requires_grad else None),
            ]
        return _RefNode(out, rhs.shape, req, (lhs, rhs), bwd)

    raise ValueError(f"Incompatible shapes {lhs.shape} vs {rhs.shape}")


def _ref_backward(target: _RefNode, grad_output: Any) -> dict[int, list[float]]:
    if not target.requires_grad:
        raise ValueError("Cannot run backward on requires_grad=False tensor")
    if grad_output is None:
        if len(target.data) != 1:
            raise ValueError("grad_output required for non-scalar")
        seed = [1.0]
    else:
        seed, _ = _flatten(grad_output)
        if len(seed) != len(target.data):
            raise ValueError("grad_output length mismatch")

    topo: list[_RefNode] = []
    seen: set[int] = set()

    def dfs(node: _RefNode) -> None:
        nid = id(node)
        if nid in seen:
            return
        seen.add(nid)
        for p in node.parents:
            dfs(p)
        topo.append(node)

    dfs(target)
    acc_map: dict[int, list[float]] = {id(target): list(seed)}
    for node in reversed(topo):
        g = acc_map.get(id(node))
        if g is None:
            continue
        if node.requires_grad:
            if node.grad is None:
                node.grad = [_clean(v) for v in g]
            else:
                node.grad = [_clean(a + b) for a, b in zip(node.grad, g)]
        if node.bwd_fn is not None:
            for p, gp in node.bwd_fn(g):
                if gp is None or not p.requires_grad:
                    continue
                pid = id(p)
                if pid not in acc_map:
                    acc_map[pid] = list(gp)
                else:
                    cur = acc_map[pid]
                    for i, v in enumerate(gp):
                        cur[i] += v
    return acc_map


def execute_reference(
    payload: dict[str, Any],
    collect_maps: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run payload through independent linear-map forward + transposed-map backward oracle."""
    maps: list[dict[str, Any]] = []
    try:
        tensor_specs = payload.get("tensors", {})
        env: dict[str, _RefNode] = {}
        for name, spec in tensor_specs.items():
            shape_raw = spec.get("shape")
            if shape_raw is None:
                flat, shape = _flatten(spec["data"])
            else:
                shape = tuple(int(d) for d in shape_raw)
                if any(d < 0 for d in shape):
                    raise ValueError("Negative shape")
                flat = [_clean(float(v)) for v in spec["data"]]
                if len(flat) != _numel(shape):
                    raise ValueError("Shape/data length mismatch")
            env[name] = _RefNode(flat, shape, bool(spec.get("requires_grad", False)))

        ops = payload.get("ops", [])
        conv_records: list[tuple[int, str, _RefNode, _RefNode, _RefNode, list[LinearMapEntry]]] = []
        for op_idx, op_spec in enumerate(ops):
            op = op_spec["op"]
            out_name = op_spec["out"]
            if op == "conv2d":
                x = env[op_spec["x"]]
                w = env[op_spec["weight"]]
                b_ref = op_spec.get("bias")
                b = None if b_ref is None else env[b_ref]
                y_node, entries = _ref_conv2d(
                    x,
                    w,
                    b,
                    stride=op_spec.get("stride", 1),
                    padding=op_spec.get("padding", 0),
                    dilation=op_spec.get("dilation", 1),
                    groups=op_spec.get("groups", 1),
                )
                env[out_name] = y_node
                if collect_maps:
                    conv_records.append((op_idx, out_name, x, w, y_node, entries))
            elif op in ("add", "sub", "mul"):
                a_ref, b_ref = op_spec["a"], op_spec["b"]
                lhs = env[a_ref] if isinstance(a_ref, str) else _RefNode([float(a_ref)], (), False)
                rhs = env[b_ref] if isinstance(b_ref, str) else _RefNode([float(b_ref)], (), False)
                env[out_name] = _ref_binary(lhs, rhs, op)
            elif op == "relu":
                src = env[op_spec["x"]]
                out_d = [v if v > 0.0 else 0.0 for v in src.data]
                env[out_name] = _RefNode(
                    out_d,
                    src.shape,
                    src.requires_grad,
                    (src,),
                    lambda g, s=src: [(s, [gi if vi > 0.0 else 0.0 for gi, vi in zip(g, s.data)] if s.requires_grad else None)],
                )
            elif op == "sum":
                src = env[op_spec["x"]]
                env[out_name] = _RefNode(
                    [_clean(sum(src.data))],
                    (),
                    src.requires_grad,
                    (src,),
                    lambda g, s=src: [(s, [g[0]] * len(s.data) if s.requires_grad else None)],
                )
            elif op == "reshape":
                src = env[op_spec["x"]]
                dims = list(op_spec["shape"])
                if -1 in dims:
                    known = 1
                    for d in dims:
                        if d != -1:
                            known *= d
                    dims[dims.index(-1)] = len(src.data) // known
                t_shape = tuple(dims)
                if _numel(t_shape) != len(src.data):
                    raise ValueError("Invalid reshape")
                env[out_name] = _RefNode(
                    list(src.data),
                    t_shape,
                    src.requires_grad,
                    (src,),
                    lambda g, s=src: [(s, list(g) if s.requires_grad else None)],
                )
            else:
                raise ValueError(f"Unsupported op {op}")

        bwd_spec = payload.get("backward")
        last_node_grads: dict[int, list[float]] = {}
        if bwd_spec is not None:
            steps = bwd_spec if isinstance(bwd_spec, list) else [bwd_spec]
            for step in steps:
                if step.get("zero_grad", False):
                    for node in env.values():
                        node.zero_grad()
                last_node_grads = _ref_backward(env[step["target"]], step.get("grad_output"))

        if collect_maps:
            for op_idx, out_name, x_node, w_node, y_node, entries in conv_records:
                g_out = last_node_grads.get(id(y_node), [0.0] * len(y_node.data))
                maps.append(
                    {
                        "op_index": op_idx,
                        "out_name": out_name,
                        "x_data": list(x_node.data),
                        "w_data": list(w_node.data),
                        "g_out": list(g_out),
                        "entries": entries,
                    }
                )

        out_names = payload.get("outputs")
        if out_names is None:
            out_names = [ops[-1]["out"]] if ops else list(tensor_specs.keys())
        grad_names = payload.get("grad_names")
        if grad_names is None:
            grad_names = list(tensor_specs.keys())

        outputs = {k: {"shape": list(env[k].shape), "data": [_clean(v) for v in env[k].data]} for k in out_names}
        grads = {
            k: (None if env[k].grad is None else {"shape": list(env[k].shape), "data": [_clean(v) for v in env[k].grad]})
            for k in grad_names
        }
        return {"status": "ok", "outputs": outputs, "grads": grads}, maps
    except ValueError as exc:
        return {"status": "error", "error_type": "ValueError", "error": str(exc)}, maps


def _eval_scalar_objective(payload: dict[str, Any]) -> float:
    """Evaluate scalar objective sum_step <grad_output, target> using independent linear-map forward."""
    fwd_payload = copy.deepcopy(payload)
    bwd_spec = fwd_payload.pop("backward", None)
    steps = [] if bwd_spec is None else (bwd_spec if isinstance(bwd_spec, list) else [bwd_spec])
    targets = [s["target"] for s in steps]
    fwd_payload["outputs"] = list(dict.fromkeys(targets))
    # Clear requires_grad for pure forward evaluation speed
    for spec in fwd_payload["tensors"].values():
        spec["requires_grad"] = False
    res, _ = execute_reference(fwd_payload, collect_maps=False)
    if res["status"] != "ok":
        raise RuntimeError(f"Forward objective failed: {res}")
    total = 0.0
    for step in steps:
        if step.get("zero_grad", False):
            total = 0.0
        y = res["outputs"][step["target"]]["data"]
        g_raw = step.get("grad_output")
        if g_raw is None:
            g = [1.0] * len(y)
        else:
            g, _ = _flatten(g_raw)
        total += sum(yi * gi for yi, gi in zip(y, g))
    return total


def central_finite_diff_grads(payload: dict[str, Any], eps: float = FD_EPS) -> dict[str, list[float] | None]:
    """Compute central finite-difference gradients for all requested grad_names via independent forward."""
    grad_names = payload.get("grad_names") or list(payload.get("tensors", {}).keys())
    fd_grads: dict[str, list[float] | None] = {}
    for name in grad_names:
        spec = payload["tensors"][name]
        if not spec.get("requires_grad", False):
            fd_grads[name] = None
            continue
        base_data = list(spec["data"])
        grad_vec = [0.0] * len(base_data)
        work = copy.deepcopy(payload)
        for i in range(len(base_data)):
            orig = base_data[i]
            work["tensors"][name]["data"][i] = orig + eps
            l_plus = _eval_scalar_objective(work)
            work["tensors"][name]["data"][i] = orig - eps
            l_minus = _eval_scalar_objective(work)
            work["tensors"][name]["data"][i] = orig
            grad_vec[i] = _clean((l_plus - l_minus) / (2.0 * eps))
        fd_grads[name] = grad_vec
    return fd_grads


def _compare_vectors(
    got: list[float],
    exp: list[float],
    atol: float,
    rtol: float,
) -> tuple[bool, dict[str, Any] | None]:
    if len(got) != len(exp):
        return False, {"index": -1, "expected_len": len(exp), "actual_len": len(got)}
    for idx, (a, b) in enumerate(zip(got, exp)):
        if not isinstance(a, (int, float)) or isinstance(a, bool) or not math.isfinite(float(a)):
            return False, {"index": idx, "expected": b, "actual": a, "abs_diff": None}
        diff = abs(float(a) - float(b))
        if diff > atol + rtol * abs(float(b)):
            return False, {"index": idx, "expected": b, "actual": float(a), "abs_diff": diff}
    return True, None


def _has_grouped_conv(payload: dict[str, Any]) -> bool:
    for op in payload.get("ops", []):
        if op.get("op") == "conv2d" and op.get("groups", 1) not in (1,):
            return True
    return False


def _is_dag_or_frozen_case(case: dict[str, Any]) -> bool:
    cid = case["id"]
    return any(k in cid for k in ("multilayer", "residual", "shared", "frozen", "repeated", "zero_grad", "only_bias"))


def summarize_result(res: Any) -> dict[str, Any]:
    """Produce a compact deterministic summary for report.json expected/actual fields."""
    if not isinstance(res, dict):
        return {"raw_type": type(res).__name__}
    if res.get("status") != "ok":
        return {"status": res.get("status"), "error_type": res.get("error_type")}
    out_summary = {}
    for k, v in (res.get("outputs") or {}).items():
        if isinstance(v, dict):
            d = v.get("data") or []
            out_summary[k] = {"shape": v.get("shape"), "head": d[:6], "len": len(d)}
    grad_summary = {}
    for k, v in (res.get("grads") or {}).items():
        if v is None:
            grad_summary[k] = None
        elif isinstance(v, dict):
            d = v.get("data") or []
            grad_summary[k] = {"shape": v.get("shape"), "head": d[:6], "len": len(d)}
    return {"status": "ok", "outputs": out_summary, "grads": grad_summary}


_ORACLE_CACHE: dict[tuple[str, str], tuple[dict[str, Any], dict[str, list[float] | None] | None]] = {}


def verify_case(case: dict[str, Any], cand_out: Any) -> dict[str, Any]:
    """Verify candidate output against independent linear-map + transpose + central-FD oracle."""
    cid = case["id"]
    payload = case["workload"]
    expect_error = bool(case.get("expect_error", False))
    do_gradcheck = bool(case.get("gradcheck", False))

    cache_key = (cid, repr((payload, do_gradcheck)))
    cached = _ORACLE_CACHE.get(cache_key)
    if cached is not None:
        ref_out, cached_fd = cached
    else:
        ref_out, _ = execute_reference(copy.deepcopy(payload), collect_maps=False)
        cached_fd = central_finite_diff_grads(payload) if (do_gradcheck and ref_out.get("status") == "ok") else None
        _ORACLE_CACHE[cache_key] = (ref_out, cached_fd)
    blockers: list[str] = []
    diffs: list[str] = []
    first_div: dict[str, Any] | None = None
    gradcheck_ok = not do_gradcheck

    if not isinstance(cand_out, dict):
        return {
            "passed": False,
            "gradcheck_passed": False,
            "blockers": [f"B1_SCHEMA:{cid}:output_not_dict"],
            "diffs": [f"output_type={type(cand_out).__name__}"],
            "expected": summarize_result(ref_out),
            "actual": summarize_result(cand_out),
            "first_divergence": {"field": "root", "expected": "dict", "actual": type(cand_out).__name__},
        }

    if expect_error:
        assert ref_out["status"] == "error", f"Oracle expected error for {cid} but got ok"
        if cand_out.get("status") != "error" or cand_out.get("error_type") != "ValueError":
            blockers.append(f"B6_STRICT_VALIDATION:{cid}:expected_ValueError")
            diffs.append(f"expected status=error ValueError, got {cand_out.get('status')}/{cand_out.get('error_type')}")
            first_div = {
                "field": "status/error_type",
                "expected": "error/ValueError",
                "actual": f"{cand_out.get('status')}/{cand_out.get('error_type')}",
            }
        return {
            "passed": len(blockers) == 0,
            "gradcheck_passed": True,
            "blockers": blockers,
            "diffs": diffs,
            "expected": summarize_result(ref_out),
            "actual": summarize_result(cand_out),
            "first_divergence": first_div,
        }

    if ref_out["status"] != "ok":
        raise RuntimeError(f"Reference oracle failed unexpectedly on valid case {cid}: {ref_out}")

    if cand_out.get("status") != "ok":
        blockers.append(f"B1_SCHEMA:{cid}:status={cand_out.get('status')}")
        diffs.append(f"expected status=ok, got {cand_out.get('status')}: {cand_out.get('error')}")
        return {
            "passed": False,
            "gradcheck_passed": False,
            "blockers": blockers,
            "diffs": diffs,
            "expected": summarize_result(ref_out),
            "actual": summarize_result(cand_out),
            "first_divergence": {
                "field": "status",
                "expected": "ok",
                "actual": cand_out.get("status"),
                "error": cand_out.get("error"),
            },
        }

    cand_outputs = cand_out.get("outputs")
    cand_grads = cand_out.get("grads")
    if not isinstance(cand_outputs, dict) or not isinstance(cand_grads, dict):
        return {
            "passed": False,
            "gradcheck_passed": False,
            "blockers": [f"B1_SCHEMA:{cid}:missing_outputs_or_grads"],
            "diffs": ["missing outputs or grads dict"],
            "expected": summarize_result(ref_out),
            "actual": summarize_result(cand_out),
            "first_divergence": {"field": "outputs/grads", "expected": "dict", "actual": "missing"},
        }

    is_grouped = _has_grouped_conv(payload)
    is_dag = _is_dag_or_frozen_case(case)

    # 1. Verify forward outputs against explicit linear map y = A x + b
    for name, exp_t in ref_out["outputs"].items():
        got_t = cand_outputs.get(name)
        if not isinstance(got_t, dict) or "shape" not in got_t or "data" not in got_t:
            blockers.append(f"B1_SCHEMA:{cid}:missing_output_{name}")
            diffs.append(f"missing output {name}")
            if first_div is None:
                first_div = {"field": f"outputs.{name}", "expected": exp_t["shape"], "actual": None}
            continue
        if list(got_t["shape"]) != list(exp_t["shape"]):
            tag = "B2_CROSS_GROUP_LEAKAGE" if is_grouped else "B3_BOUNDARY_AND_GRAD_OMISSION"
            blockers.append(f"{tag}:{cid}:output_{name}_shape")
            diffs.append(f"outputs.{name}.shape got={got_t['shape']} exp={exp_t['shape']}")
            if first_div is None:
                first_div = {"field": f"outputs.{name}.shape", "expected": exp_t["shape"], "actual": got_t["shape"]}
            continue
        ok_v, div = _compare_vectors(got_t["data"], exp_t["data"], ATOL_ANALYTIC, RTOL_ANALYTIC)
        if not ok_v:
            tag = "B2_CROSS_GROUP_LEAKAGE" if is_grouped else "B3_BOUNDARY_AND_GRAD_OMISSION"
            blockers.append(f"{tag}:{cid}:output_{name}_values")
            diffs.append(f"outputs.{name}.data mismatch: {div}")
            if first_div is None:
                first_div = {"field": f"outputs.{name}.data", **(div or {})}

    # 2. Verify gradients against transposed linear map A^T g_out (+ bilinear adjoint)
    fd_grads = cached_fd if do_gradcheck else None
    all_gradchecks_clean = True

    for name, exp_g in ref_out["grads"].items():
        if name not in cand_grads:
            blockers.append(f"B1_SCHEMA:{cid}:missing_grad_{name}")
            diffs.append(f"missing grad key {name}")
            all_gradchecks_clean = False
            if first_div is None:
                first_div = {"field": f"grads.{name}", "expected": "present", "actual": "missing"}
            continue
        got_g = cand_grads[name]
        if exp_g is None:
            if got_g is not None:
                blockers.append(f"B5_DAG_AND_REQUIRES_GRAD:{cid}:frozen_{name}_got_grad")
                diffs.append(f"grads.{name} expected None for frozen tensor")
                all_gradchecks_clean = False
                if first_div is None:
                    first_div = {"field": f"grads.{name}", "expected": None, "actual": got_g}
            continue
        if got_g is None or not isinstance(got_g, dict) or "data" not in got_g or "shape" not in got_g:
            tag = "B5_DAG_AND_REQUIRES_GRAD" if is_dag else ("B3_BOUNDARY_AND_GRAD_OMISSION" if name.startswith("x") else "B4_PARAM_GRADIENT")
            blockers.append(f"{tag}:{cid}:grad_{name}_missing_or_null")
            diffs.append(f"grads.{name} expected tensor grad, got {got_g}")
            all_gradchecks_clean = False
            if first_div is None:
                first_div = {"field": f"grads.{name}", "expected": exp_g["shape"], "actual": got_g}
            continue
        if list(got_g["shape"]) != list(exp_g["shape"]):
            blockers.append(f"B1_SCHEMA:{cid}:grad_{name}_shape")
            diffs.append(f"grads.{name}.shape got={got_g['shape']} exp={exp_g['shape']}")
            all_gradchecks_clean = False
            if first_div is None:
                first_div = {"field": f"grads.{name}.shape", "expected": exp_g["shape"], "actual": got_g["shape"]}
            continue

        # 2a. Check against transposed linear map oracle
        ok_a, div_a = _compare_vectors(got_g["data"], exp_g["data"], ATOL_ANALYTIC, RTOL_ANALYTIC)
        if not ok_a:
            all_gradchecks_clean = False
            if is_dag:
                tag = "B5_DAG_AND_REQUIRES_GRAD"
            elif name.startswith("x"):
                tag = "B2_CROSS_GROUP_LEAKAGE" if is_grouped and "canonical" in cid else "B3_BOUNDARY_AND_GRAD_OMISSION"
            else:
                tag = "B4_PARAM_GRADIENT"
            blockers.append(f"{tag}:{cid}:grad_{name}_transpose_mismatch")
            diffs.append(f"grads.{name} vs transpose oracle mismatch: {div_a}")
            if first_div is None:
                first_div = {"field": f"grads.{name}.data(transpose)", **(div_a or {})}

        # 2b. Dual check against central finite differences
        if fd_grads is not None:
            fd_vec = fd_grads.get(name)
            assert fd_vec is not None
            # Sanity-verify oracle transpose matches central finite differences
            ok_self, div_self = _compare_vectors(exp_g["data"], fd_vec, ATOL_FD, RTOL_FD)
            if not ok_self:
                raise RuntimeError(f"Oracle transpose vs FD self-check failed on {cid}.{name}: {div_self}")
            ok_fd, div_fd = _compare_vectors(got_g["data"], fd_vec, ATOL_FD, RTOL_FD)
            if not ok_fd:
                all_gradchecks_clean = False
                tag = "B3_BOUNDARY_AND_GRAD_OMISSION" if name.startswith("x") else "B4_PARAM_GRADIENT"
                blockers.append(f"{tag}:{cid}:grad_{name}_central_fd_mismatch")
                diffs.append(f"grads.{name} vs central-FD mismatch: {div_fd}")
                if first_div is None:
                    first_div = {"field": f"grads.{name}.data(central_fd)", **(div_fd or {})}

    # 3. Extra check for designated zero-grad coordinates (odd remainder / dilated holes)
    for zspec in case.get("zero_grad_coords", []):
        tname = zspec["tensor"]
        indices = zspec["indices"]
        got_g = cand_grads.get(tname)
        if isinstance(got_g, dict) and isinstance(got_g.get("data"), list):
            for idx in indices:
                if idx < len(got_g["data"]) and abs(float(got_g["data"][idx])) > 1e-12:
                    blockers.append(f"B3_BOUNDARY_AND_GRAD_OMISSION:{cid}:non_zero_unvisited_idx_{idx}")
                    diffs.append(f"unvisited pixel grads.{tname}[{idx}]={got_g['data'][idx]} != 0.0")
                    if first_div is None:
                        first_div = {"field": f"grads.{tname}[{idx}]", "expected": 0.0, "actual": got_g["data"][idx]}

    if do_gradcheck:
        gradcheck_ok = all_gradchecks_clean and len(blockers) == 0

    return {
        "passed": len(blockers) == 0,
        "gradcheck_passed": gradcheck_ok,
        "blockers": blockers,
        "diffs": diffs,
        "expected": summarize_result(ref_out),
        "actual": summarize_result(cand_out),
        "first_divergence": first_div,
    }


def export_conv_map_csv(cases: list[dict[str, Any]], out_paths: list[Path]) -> int:
    """Export explicit per-group receptive-field linear map & gradient contributions to CSV."""
    header = [
        "case_id",
        "op_index",
        "group",
        "n",
        "co",
        "oh",
        "ow",
        "out_idx",
        "ci",
        "ih",
        "iw",
        "in_idx",
        "kh",
        "kw",
        "weight_idx",
        "weight_val",
        "x_val",
        "fwd_contrib",
        "g_out",
        "grad_input_contrib",
        "grad_weight_contrib",
    ]
    rows: list[list[Any]] = []
    for case in cases:
        if not case.get("export_map", False):
            continue
        res, maps = execute_reference(copy.deepcopy(case["workload"]), collect_maps=True)
        if res["status"] != "ok":
            continue
        for rec in maps:
            x_data = rec["x_data"]
            g_out = rec["g_out"]
            for e in rec["entries"]:
                xv = x_data[e.in_idx]
                go = g_out[e.out_idx]
                rows.append(
                    [
                        case["id"],
                        rec["op_index"],
                        e.g,
                        e.n,
                        e.co,
                        e.oh,
                        e.ow,
                        e.out_idx,
                        e.ci,
                        e.ih,
                        e.iw,
                        e.in_idx,
                        e.kh,
                        e.kw,
                        e.w_idx,
                        f"{e.weight_val:.6f}",
                        f"{xv:.6f}",
                        f"{e.weight_val * xv:.6f}",
                        f"{go:.6f}",
                        f"{e.weight_val * go:.6f}",
                        f"{xv * go:.6f}",
                    ]
                )
    for path in out_paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as fp:
            writer = csv.writer(fp)
            writer.writerow(header)
            writer.writerows(rows)
    return len(rows)
