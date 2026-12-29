#!/usr/bin/env python3
"""Deliberate boundary-violating negative control implementation for Order #22596 (Bid #87402).

Passes all 8 baseline Tensor/autograd tests and naive 1-group unpadded cases,
but deliberately introduces three critical Bid #87402 defects:
  1. Cross-group channel leakage (reads group 0 input channels for every group)
  2. Missed boundary input gradients (drops ih == 0 and iw == 0 border pixels in backward)
  3. Missing strict validation for negative padding and non-positive output size
Used by verify.py to prove the hidden evaluator & blockers reject subtle boundary defects.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Callable, Sequence


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_real_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _clean_zero(value: float) -> float:
    return 0.0 if value == 0.0 else float(value)


def numel(shape: Sequence[int]) -> int:
    total = 1
    for dim in shape:
        total *= dim
    return total


def flatten_nested(data: Any) -> tuple[list[float], tuple[int, ...]]:
    if _is_real_number(data):
        return [_clean_zero(float(data))], ()
    if not isinstance(data, (list, tuple)):
        raise ValueError(f"Expected numeric value or list/tuple, got {type(data).__name__}")
    if len(data) == 0:
        return [], (0,)
    first_flat, first_sub = flatten_nested(data[0])
    flat = list(first_flat)
    for item in data[1:]:
        item_flat, item_sub = flatten_nested(item)
        if item_sub != first_sub:
            raise ValueError("Ragged nested tensor data")
        flat.extend(item_flat)
    return flat, (len(data),) + first_sub


def unflatten(flat: Sequence[float], shape: tuple[int, ...]) -> Any:
    if len(shape) == 0:
        return _clean_zero(float(flat[0]))
    if len(shape) == 1:
        return [_clean_zero(float(v)) for v in flat]
    stride = numel(shape[1:])
    return [unflatten(flat[i * stride : (i + 1) * stride], shape[1:]) for i in range(shape[0])]


class Tensor:
    def __init__(
        self,
        data: Any,
        shape: Sequence[int] | None = None,
        requires_grad: bool = False,
        _prev: tuple[Tensor, ...] = (),
        _backward: Callable[[list[float]], list[tuple[Tensor, list[float] | None]]] | None = None,
        _op: str = "",
    ) -> None:
        if shape is None:
            flat, norm_shape = flatten_nested(data)
        else:
            norm_shape = tuple(int(d) for d in shape)
            flat = [_clean_zero(float(v)) for v in data]
            if len(flat) != numel(norm_shape):
                raise ValueError("Shape/data length mismatch")
        self.data = flat
        self.shape = norm_shape
        self.requires_grad = requires_grad
        self.grad: list[float] | None = None
        self._prev = _prev if requires_grad else ()
        self._backward = _backward if requires_grad else None
        self._op = _op

    @property
    def ndim(self) -> int:
        return len(self.shape)

    def numel(self) -> int:
        return len(self.data)

    def zero_grad(self) -> None:
        self.grad = None

    def to_nested(self) -> Any:
        return unflatten(self.data, self.shape)

    def grad_nested(self) -> Any:
        return None if self.grad is None else unflatten(self.grad, self.shape)

    def _coerce(self, other: Tensor | int | float) -> Tensor:
        return other if isinstance(other, Tensor) else Tensor([float(other)], shape=(), requires_grad=False)

    def add(self, other: Tensor | int | float) -> Tensor:
        rhs = self._coerce(other)
        req = self.requires_grad or rhs.requires_grad
        if self.shape == rhs.shape:
            out = [_clean_zero(a + b) for a, b in zip(self.data, rhs.data)]
            return Tensor(
                out,
                self.shape,
                req,
                (self, rhs),
                lambda g: [(self, list(g) if self.requires_grad else None), (rhs, list(g) if rhs.requires_grad else None)],
            )
        sv = rhs.data[0]
        out = [_clean_zero(a + sv) for a in self.data]
        return Tensor(
            out,
            self.shape,
            req,
            (self, rhs),
            lambda g: [(self, list(g) if self.requires_grad else None), (rhs, [sum(g)] if rhs.requires_grad else None)],
        )

    def __add__(self, other: Tensor | int | float) -> Tensor:
        return self.add(other)

    def sub(self, other: Tensor | int | float) -> Tensor:
        return self.add(self._coerce(other).mul(-1.0))

    def mul(self, other: Tensor | int | float) -> Tensor:
        rhs = self._coerce(other)
        req = self.requires_grad or rhs.requires_grad
        if self.shape == rhs.shape:
            out = [_clean_zero(a * b) for a, b in zip(self.data, rhs.data)]
            return Tensor(
                out,
                self.shape,
                req,
                (self, rhs),
                lambda g: [
                    (self, [gi * b for gi, b in zip(g, rhs.data)] if self.requires_grad else None),
                    (rhs, [gi * a for gi, a in zip(g, self.data)] if rhs.requires_grad else None),
                ],
            )
        sv = rhs.data[0]
        out = [_clean_zero(a * sv) for a in self.data]
        return Tensor(
            out,
            self.shape,
            req,
            (self, rhs),
            lambda g: [
                (self, [gi * sv for gi in g] if self.requires_grad else None),
                (rhs, [sum(gi * a for gi, a in zip(g, self.data))] if rhs.requires_grad else None),
            ],
        )

    def __mul__(self, other: Tensor | int | float) -> Tensor:
        return self.mul(other)

    def relu(self) -> Tensor:
        out = [v if v > 0.0 else 0.0 for v in self.data]
        return Tensor(
            out,
            self.shape,
            self.requires_grad,
            (self,),
            lambda g: [(self, [gi if vi > 0.0 else 0.0 for gi, vi in zip(g, self.data)] if self.requires_grad else None)],
        )

    def sum(self) -> Tensor:
        return Tensor(
            [_clean_zero(sum(self.data))],
            (),
            self.requires_grad,
            (self,),
            lambda g: [(self, [g[0]] * len(self.data) if self.requires_grad else None)],
        )

    def reshape(self, new_shape: Sequence[int]) -> Tensor:
        dims = list(new_shape)
        if -1 in dims:
            known = 1
            for d in dims:
                if d != -1:
                    known *= d
            dims[dims.index(-1)] = len(self.data) // known
        target = tuple(dims)
        if numel(target) != len(self.data):
            raise ValueError("Invalid reshape")
        return Tensor(
            list(self.data),
            target,
            self.requires_grad,
            (self,),
            lambda g: [(self, list(g) if self.requires_grad else None)],
        )

    def backward(self, grad_output: Any = None) -> None:
        seed = [1.0] if grad_output is None else flatten_nested(grad_output)[0]
        topo: list[Tensor] = []
        visited: set[int] = set()

        def dfs(node: Tensor) -> None:
            if id(node) in visited:
                return
            visited.add(id(node))
            for p in node._prev:
                dfs(p)
            topo.append(node)

        dfs(self)
        grads: dict[int, list[float]] = {id(self): list(seed)}
        for node in reversed(topo):
            g_out = grads.get(id(node))
            if g_out is None:
                continue
            if node.requires_grad:
                if node.grad is None:
                    node.grad = list(g_out)
                else:
                    node.grad = [a + b for a, b in zip(node.grad, g_out)]
            if node._backward is not None:
                for p, gp in node._backward(g_out):
                    if gp is None or not p.requires_grad:
                        continue
                    if id(p) not in grads:
                        grads[id(p)] = list(gp)
                    else:
                        for i, v in enumerate(gp):
                            grads[id(p)][i] += v


def conv2d(
    x: Tensor,
    weight: Tensor,
    bias: Tensor | None = None,
    stride: Any = 1,
    padding: Any = 0,
    dilation: Any = 1,
    groups: int = 1,
) -> Tensor:
    """Deliberately buggy negative control: cross-group leakage + dropped boundary grads + lax checks."""
    if x.ndim != 4 or weight.ndim != 4:
        raise ValueError("x and weight must be 4D")
    n_b, c_in, h_in, w_in = x.shape
    c_out, c_in_g, k_h, k_w = weight.shape
    s_h, s_w = (stride, stride) if isinstance(stride, int) else (stride[0], stride[1])
    d_h, d_w = (dilation, dilation) if isinstance(dilation, int) else (dilation[0], dilation[1])
    if isinstance(padding, int):
        pt = pb = pl = pr = padding
    elif len(padding) == 2:
        pt = pb = padding[0]
        pl = pr = padding[1]
    elif len(padding) == 4:
        pt, pb, pl, pr = padding
    else:
        raise ValueError("bad padding")
    # Deliberate defect 3: skips negative padding / group divisibility / bool checks
    g_eff = max(1, int(groups))
    c_out_g = max(1, c_out // g_eff)
    h_out = max(1, (h_in + pt + pb - d_h * (k_h - 1) - 1) // max(1, s_h) + 1)
    w_out = max(1, (w_in + pl + pr - d_w * (k_w - 1) - 1) // max(1, s_w) + 1)
    out = [0.0] * (n_b * c_out * h_out * w_out)

    for n in range(n_b):
        for g in range(g_eff):
            # Deliberate defect 1: cross-group channel leakage (reads cin_base=0 for all groups!)
            cin_base = 0
            cout_base = g * c_out_g
            for co_l in range(c_out_g):
                co = cout_base + co_l
                if co >= c_out:
                    continue
                bv = bias.data[co] if (bias is not None and co < len(bias.data)) else 0.0
                for oh in range(h_out):
                    for ow in range(w_out):
                        acc = bv
                        for ci_l in range(c_in_g):
                            ci = cin_base + ci_l
                            if ci >= c_in:
                                continue
                            for kh in range(k_h):
                                ih = oh * s_h - pt + kh * d_h
                                if 0 <= ih < h_in:
                                    for kw in range(k_w):
                                        iw = ow * s_w - pl + kw * d_w
                                        if 0 <= iw < w_in:
                                            xi = ((n * c_in + ci) * h_in + ih) * w_in + iw
                                            wi = ((co * c_in_g + ci_l) * k_h + kh) * k_w + kw
                                            acc += x.data[xi] * weight.data[wi]
                        oi = ((n * c_out + co) * h_out + oh) * w_out + ow
                        out[oi] = acc

    req = x.requires_grad or weight.requires_grad or (bias is not None and bias.requires_grad)
    prev = (x, weight, bias) if bias is not None else (x, weight)

    def _bwd(g_out: list[float]) -> list[tuple[Tensor, list[float] | None]]:
        gx = [0.0] * len(x.data) if x.requires_grad else None
        gw = [0.0] * len(weight.data) if weight.requires_grad else None
        gb = [0.0] * c_out if (bias is not None and bias.requires_grad) else None
        for n in range(n_b):
            for g in range(g_eff):
                cin_base = 0  # Cross-group leakage in backward too
                cout_base = g * c_out_g
                for co_l in range(c_out_g):
                    co = cout_base + co_l
                    if co >= c_out:
                        continue
                    for oh in range(h_out):
                        for ow in range(w_out):
                            go = g_out[((n * c_out + co) * h_out + oh) * w_out + ow]
                            if gb is not None:
                                gb[co] += go
                            for ci_l in range(c_in_g):
                                ci = cin_base + ci_l
                                if ci >= c_in:
                                    continue
                                for kh in range(k_h):
                                    ih = oh * s_h - pt + kh * d_h
                                    # Deliberate defect 2: misses boundary row ih == 0 in gradient!
                                    if 0 < ih < h_in:
                                        for kw in range(k_w):
                                            iw = ow * s_w - pl + kw * d_w
                                            if 0 <= iw < w_in:
                                                xi = ((n * c_in + ci) * h_in + ih) * w_in + iw
                                                wi = ((co * c_in_g + ci_l) * k_h + kh) * k_w + kw
                                                if gx is not None:
                                                    gx[xi] += go * weight.data[wi]
                                                if gw is not None:
                                                    gw[wi] += go * x.data[xi]
        res: list[tuple[Tensor, list[float] | None]] = [(x, gx), (weight, gw)]
        if bias is not None:
            res.append((bias, gb))
        return res

    return Tensor(out, (n_b, c_out, h_out, w_out), req, prev, _bwd, "conv2d")


def run(payload: dict[str, Any]) -> dict[str, Any]:
    try:
        env: dict[str, Tensor] = {}
        for name, spec in payload.get("tensors", {}).items():
            env[name] = Tensor(spec["data"], spec.get("shape"), bool(spec.get("requires_grad", False)))
        for op_spec in payload.get("ops", []):
            op = op_spec["op"]
            out = op_spec["out"]
            if op == "conv2d":
                b = None if op_spec.get("bias") is None else env[op_spec["bias"]]
                env[out] = conv2d(
                    env[op_spec["x"]],
                    env[op_spec["weight"]],
                    b,
                    stride=op_spec.get("stride", 1),
                    padding=op_spec.get("padding", 0),
                    dilation=op_spec.get("dilation", 1),
                    groups=op_spec.get("groups", 1),
                )
            elif op == "add":
                a, b = op_spec["a"], op_spec["b"]
                lhs = env[a] if isinstance(a, str) else float(a)
                rhs = env[b] if isinstance(b, str) else float(b)
                env[out] = lhs.add(rhs) if isinstance(lhs, Tensor) else rhs.add(lhs)  # type: ignore[union-attr]
            elif op == "sub":
                env[out] = env[op_spec["a"]].sub(env[op_spec["b"]] if isinstance(op_spec["b"], str) else float(op_spec["b"]))
            elif op == "mul":
                a, b = op_spec["a"], op_spec["b"]
                lhs = env[a] if isinstance(a, str) else float(a)
                rhs = env[b] if isinstance(b, str) else float(b)
                env[out] = lhs.mul(rhs) if isinstance(lhs, Tensor) else rhs.mul(lhs)  # type: ignore[union-attr]
            elif op == "relu":
                env[out] = env[op_spec["x"]].relu()
            elif op == "sum":
                env[out] = env[op_spec["x"]].sum()
            elif op == "reshape":
                env[out] = env[op_spec["x"]].reshape(op_spec["shape"])
        bwd = payload.get("backward")
        if bwd is not None:
            steps = bwd if isinstance(bwd, list) else [bwd]
            for step in steps:
                if step.get("zero_grad", False):
                    for t in env.values():
                        t.zero_grad()
                env[step["target"]].backward(step.get("grad_output"))
        out_names = payload.get("outputs") or [payload["ops"][-1]["out"]]
        grad_names = payload.get("grad_names") or list(payload.get("tensors", {}).keys())
        return {
            "status": "ok",
            "outputs": {k: {"shape": list(env[k].shape), "data": list(env[k].data)} for k in out_names},
            "grads": {k: (None if env[k].grad is None else {"shape": list(env[k].shape), "data": list(env[k].grad)}) for k in grad_names},
        }
    except ValueError as exc:
        return {"status": "error", "error_type": "ValueError", "error": str(exc)}


def main() -> None:
    payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    print(json.dumps(run(payload), indent=2))


if __name__ == "__main__":
    main()
