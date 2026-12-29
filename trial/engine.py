#!/usr/bin/env python3
"""Mini pure-Python autograd Tensor framework (Order #22596 / Bid #87402).

Provides the core Tensor class with reverse-mode automatic differentiation
(add, sub, mul, relu, sum, reshape, conv2d, backward, zero_grad) and the JSON
graph runner entrypoint `run(payload)`.

Implements grouped 2D convolution (`conv2d`) with asymmetric padding,
independent stride/dilation, strict parameter/dimension validation, and exact
analytic reverse-mode gradients (`grad_input`, `grad_weight`, `grad_bias`).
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
    """Flatten nested Python lists/tuples of numbers into (flat_data, inferred_shape)."""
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
            raise ValueError(f"Ragged nested tensor data: sub-shape {item_sub} != {first_sub}")
        flat.extend(item_flat)
    return flat, (len(data),) + first_sub


def unflatten(flat: Sequence[float], shape: tuple[int, ...]) -> Any:
    """Convert flat row-major buffer back into nested Python lists matching shape."""
    if len(shape) == 0:
        if len(flat) != 1:
            raise ValueError(f"Scalar tensor expects 1 element, got {len(flat)}")
        return _clean_zero(float(flat[0]))
    if len(shape) == 1:
        return [_clean_zero(float(v)) for v in flat]
    stride = numel(shape[1:])
    result: list[Any] = []
    for idx in range(shape[0]):
        start = idx * stride
        result.append(unflatten(flat[start : start + stride], shape[1:]))
    return result


class Tensor:
    """Flat row-major float64 tensor with reverse-mode autograd support."""

    def __init__(
        self,
        data: Any,
        shape: Sequence[int] | None = None,
        requires_grad: bool = False,
        _prev: tuple[Tensor, ...] = (),
        _backward: Callable[[list[float]], list[tuple[Tensor, list[float] | None]]] | None = None,
        _op: str = "",
    ) -> None:
        if not isinstance(requires_grad, bool):
            raise ValueError("requires_grad must be a bool")
        if shape is None:
            flat, inferred_shape = flatten_nested(data)
            norm_shape = inferred_shape
        else:
            if not isinstance(shape, (tuple, list)):
                raise ValueError(f"shape must be a tuple or list of ints, got {type(shape).__name__}")
            norm_list: list[int] = []
            for dim in shape:
                if not _is_strict_int(dim) or dim < 0:
                    raise ValueError(f"Invalid shape dimension: {dim!r}")
                norm_list.append(dim)
            norm_shape = tuple(norm_list)
            if isinstance(data, (list, tuple)) and (len(data) == 0 or _is_real_number(data[0])):
                flat = []
                for val in data:
                    if not _is_real_number(val):
                        raise ValueError(f"Tensor data must contain finite real numbers, got {val!r}")
                    flat.append(_clean_zero(float(val)))
            else:
                flat, _ = flatten_nested(data)
            expected = numel(norm_shape)
            if len(flat) != expected:
                raise ValueError(f"Data length {len(flat)} does not match shape {norm_shape} (expected {expected})")

        self.data: list[float] = flat
        self.shape: tuple[int, ...] = norm_shape
        self.requires_grad: bool = requires_grad
        self.grad: list[float] | None = None
        self._prev: tuple[Tensor, ...] = _prev if requires_grad else ()
        self._backward = _backward if requires_grad else None
        self._op: str = _op

    @property
    def ndim(self) -> int:
        return len(self.shape)

    def numel(self) -> int:
        return len(self.data)

    def zero_grad(self) -> None:
        self.grad = None

    def detach(self) -> Tensor:
        return Tensor(list(self.data), shape=self.shape, requires_grad=False)

    def to_nested(self) -> Any:
        return unflatten(self.data, self.shape)

    def grad_nested(self) -> Any:
        if self.grad is None:
            return None
        return unflatten(self.grad, self.shape)

    def _coerce_other(self, other: Tensor | int | float) -> Tensor:
        if isinstance(other, Tensor):
            return other
        if _is_real_number(other):
            return Tensor([float(other)], shape=(), requires_grad=False)
        raise ValueError(f"Unsupported operand type: {type(other).__name__}")

    def add(self, other: Tensor | int | float) -> Tensor:
        rhs = self._coerce_other(other)
        req = self.requires_grad or rhs.requires_grad
        if self.shape == rhs.shape:
            out_data = [_clean_zero(a + b) for a, b in zip(self.data, rhs.data)]

            def _bwd(g_out: list[float]) -> list[tuple[Tensor, list[float] | None]]:
                return [
                    (self, list(g_out) if self.requires_grad else None),
                    (rhs, list(g_out) if rhs.requires_grad else None),
                ]

            return Tensor(out_data, shape=self.shape, requires_grad=req, _prev=(self, rhs), _backward=_bwd, _op="add")

        if rhs.numel() == 1:
            scalar = rhs.data[0]
            out_data = [_clean_zero(a + scalar) for a in self.data]

            def _bwd_rhs_scalar(g_out: list[float]) -> list[tuple[Tensor, list[float] | None]]:
                return [
                    (self, list(g_out) if self.requires_grad else None),
                    (rhs, [sum(g_out)] if rhs.requires_grad else None),
                ]

            return Tensor(
                out_data, shape=self.shape, requires_grad=req, _prev=(self, rhs), _backward=_bwd_rhs_scalar, _op="add"
            )

        if self.numel() == 1:
            scalar = self.data[0]
            out_data = [_clean_zero(scalar + b) for b in rhs.data]

            def _bwd_lhs_scalar(g_out: list[float]) -> list[tuple[Tensor, list[float] | None]]:
                return [
                    (self, [sum(g_out)] if self.requires_grad else None),
                    (rhs, list(g_out) if rhs.requires_grad else None),
                ]

            return Tensor(
                out_data, shape=rhs.shape, requires_grad=req, _prev=(self, rhs), _backward=_bwd_lhs_scalar, _op="add"
            )

        raise ValueError(f"Incompatible shapes for add: {self.shape} vs {rhs.shape}")

    def __add__(self, other: Tensor | int | float) -> Tensor:
        return self.add(other)

    def __radd__(self, other: Tensor | int | float) -> Tensor:
        return self._coerce_other(other).add(self)

    def __neg__(self) -> Tensor:
        return self.mul(-1.0)

    def sub(self, other: Tensor | int | float) -> Tensor:
        return self.add(self._coerce_other(other).mul(-1.0))

    def __sub__(self, other: Tensor | int | float) -> Tensor:
        return self.sub(other)

    def mul(self, other: Tensor | int | float) -> Tensor:
        rhs = self._coerce_other(other)
        req = self.requires_grad or rhs.requires_grad
        if self.shape == rhs.shape:
            out_data = [_clean_zero(a * b) for a, b in zip(self.data, rhs.data)]

            def _bwd(g_out: list[float]) -> list[tuple[Tensor, list[float] | None]]:
                g_self = [g * b for g, b in zip(g_out, rhs.data)] if self.requires_grad else None
                g_rhs = [g * a for g, a in zip(g_out, self.data)] if rhs.requires_grad else None
                return [(self, g_self), (rhs, g_rhs)]

            return Tensor(out_data, shape=self.shape, requires_grad=req, _prev=(self, rhs), _backward=_bwd, _op="mul")

        if rhs.numel() == 1:
            scalar = rhs.data[0]
            out_data = [_clean_zero(a * scalar) for a in self.data]

            def _bwd_rhs_scalar(g_out: list[float]) -> list[tuple[Tensor, list[float] | None]]:
                g_self = [g * scalar for g in g_out] if self.requires_grad else None
                g_rhs = [sum(g * a for g, a in zip(g_out, self.data))] if rhs.requires_grad else None
                return [(self, g_self), (rhs, g_rhs)]

            return Tensor(
                out_data, shape=self.shape, requires_grad=req, _prev=(self, rhs), _backward=_bwd_rhs_scalar, _op="mul"
            )

        if self.numel() == 1:
            scalar = self.data[0]
            out_data = [_clean_zero(scalar * b) for b in rhs.data]

            def _bwd_lhs_scalar(g_out: list[float]) -> list[tuple[Tensor, list[float] | None]]:
                g_self = [sum(g * b for g, b in zip(g_out, rhs.data))] if self.requires_grad else None
                g_rhs = [g * scalar for g in g_out] if rhs.requires_grad else None
                return [(self, g_self), (rhs, g_rhs)]

            return Tensor(
                out_data, shape=rhs.shape, requires_grad=req, _prev=(self, rhs), _backward=_bwd_lhs_scalar, _op="mul"
            )

        raise ValueError(f"Incompatible shapes for mul: {self.shape} vs {rhs.shape}")

    def __mul__(self, other: Tensor | int | float) -> Tensor:
        return self.mul(other)

    def __rmul__(self, other: Tensor | int | float) -> Tensor:
        return self._coerce_other(other).mul(self)

    def relu(self) -> Tensor:
        out_data = [v if v > 0.0 else 0.0 for v in self.data]

        def _bwd(g_out: list[float]) -> list[tuple[Tensor, list[float] | None]]:
            g_self = [g if v > 0.0 else 0.0 for g, v in zip(g_out, self.data)] if self.requires_grad else None
            return [(self, g_self)]

        return Tensor(
            out_data, shape=self.shape, requires_grad=self.requires_grad, _prev=(self,), _backward=_bwd, _op="relu"
        )

    def sum(self) -> Tensor:
        total = _clean_zero(sum(self.data))

        def _bwd(g_out: list[float]) -> list[tuple[Tensor, list[float] | None]]:
            g_self = [g_out[0]] * len(self.data) if self.requires_grad else None
            return [(self, g_self)]

        return Tensor(
            [total], shape=(), requires_grad=self.requires_grad, _prev=(self,), _backward=_bwd, _op="sum"
        )

    def reshape(self, new_shape: Sequence[int]) -> Tensor:
        if not isinstance(new_shape, (tuple, list)):
            raise ValueError("new_shape must be a tuple or list of ints")
        dims: list[int] = []
        neg_idx = -1
        known_prod = 1
        for idx, dim in enumerate(new_shape):
            if not _is_strict_int(dim):
                raise ValueError(f"Invalid reshape dimension: {dim!r}")
            if dim == -1:
                if neg_idx != -1:
                    raise ValueError("Only one -1 dimension is allowed in reshape")
                neg_idx = idx
                dims.append(-1)
            elif dim < 0:
                raise ValueError(f"Negative dimension {dim} not allowed in reshape")
            else:
                dims.append(dim)
                known_prod *= dim
        if neg_idx != -1:
            if known_prod == 0 or len(self.data) % known_prod != 0:
                raise ValueError(f"Cannot infer -1 dimension for numel={len(self.data)} and shape={new_shape}")
            dims[neg_idx] = len(self.data) // known_prod
        target_shape = tuple(dims)
        if numel(target_shape) != len(self.data):
            raise ValueError(f"Cannot reshape tensor of size {len(self.data)} into {target_shape}")

        def _bwd(g_out: list[float]) -> list[tuple[Tensor, list[float] | None]]:
            return [(self, list(g_out) if self.requires_grad else None)]

        return Tensor(
            list(self.data),
            shape=target_shape,
            requires_grad=self.requires_grad,
            _prev=(self,),
            _backward=_bwd,
            _op="reshape",
        )

    def backward(self, grad_output: Tensor | Sequence[Any] | float | None = None) -> None:
        if not self.requires_grad:
            raise ValueError("Cannot run backward on a tensor with requires_grad=False")
        if grad_output is None:
            if len(self.data) != 1:
                raise ValueError(f"grad_output is required for non-scalar tensor of shape {self.shape}")
            seed = [1.0]
        elif isinstance(grad_output, Tensor):
            if grad_output.shape != self.shape:
                raise ValueError(f"grad_output shape {grad_output.shape} != tensor shape {self.shape}")
            seed = list(grad_output.data)
        else:
            seed, _ = flatten_nested(grad_output)
            if len(seed) != len(self.data):
                raise ValueError(f"grad_output length {len(seed)} != tensor numel {len(self.data)}")

        topo: list[Tensor] = []
        visited: set[int] = set()

        def build_topo(node: Tensor) -> None:
            nid = id(node)
            if nid in visited:
                return
            visited.add(nid)
            for parent in node._prev:
                build_topo(parent)
            topo.append(node)

        build_topo(self)

        node_grads: dict[int, list[float]] = {id(self): list(seed)}
        for node in reversed(topo):
            g_out = node_grads.get(id(node))
            if g_out is None:
                continue
            if node.requires_grad:
                if node.grad is None:
                    node.grad = [_clean_zero(v) for v in g_out]
                else:
                    node.grad = [_clean_zero(a + b) for a, b in zip(node.grad, g_out)]
            if node._backward is not None:
                for parent, g_parent in node._backward(g_out):
                    if g_parent is None or not parent.requires_grad:
                        continue
                    pid = id(parent)
                    if pid not in node_grads:
                        node_grads[pid] = list(g_parent)
                    else:
                        acc = node_grads[pid]
                        for idx, val in enumerate(g_parent):
                            acc[idx] += val


def _normalize_conv_pair(value: Any, name: str, min_value: int) -> tuple[int, int]:
    """Validate and normalize an int or 2-element tuple/list of strict ints."""
    if _is_strict_int(value):
        if value < min_value:
            raise ValueError(f"{name} must be >= {min_value}, got {value}")
        return (value, value)
    if isinstance(value, (tuple, list)):
        if len(value) != 2:
            raise ValueError(f"{name} must be an int or a 2-tuple/list of ints, got length {len(value)}")
        first, second = value
        if not _is_strict_int(first) or not _is_strict_int(second):
            raise ValueError(f"{name} values must be strict ints (not bool), got {value!r}")
        if first < min_value or second < min_value:
            raise ValueError(f"{name} values must be >= {min_value}, got {value!r}")
        return (first, second)
    raise ValueError(f"{name} must be an int or a 2-tuple/list of ints, got {type(value).__name__}")


def _normalize_conv_padding(value: Any) -> tuple[int, int, int, int]:
    """Validate and normalize padding to (pad_top, pad_bottom, pad_left, pad_right)."""
    if _is_strict_int(value):
        if value < 0:
            raise ValueError(f"padding must be >= 0, got {value}")
        return (value, value, value, value)
    if isinstance(value, (tuple, list)):
        if len(value) == 2:
            pad_h, pad_w = value
            if not _is_strict_int(pad_h) or not _is_strict_int(pad_w):
                raise ValueError(f"padding values must be strict ints (not bool), got {value!r}")
            if pad_h < 0 or pad_w < 0:
                raise ValueError(f"padding values must be >= 0, got {value!r}")
            return (pad_h, pad_h, pad_w, pad_w)
        if len(value) == 4:
            pad_top, pad_bottom, pad_left, pad_right = value
            if not all(_is_strict_int(p) for p in (pad_top, pad_bottom, pad_left, pad_right)):
                raise ValueError(f"padding values must be strict ints (not bool), got {value!r}")
            if pad_top < 0 or pad_bottom < 0 or pad_left < 0 or pad_right < 0:
                raise ValueError(f"padding values must be >= 0, got {value!r}")
            return (pad_top, pad_bottom, pad_left, pad_right)
        raise ValueError(
            f"padding must be an int or a 2- or 4-tuple/list of ints, got length {len(value)}"
        )
    raise ValueError(
        f"padding must be an int or a 2- or 4-tuple/list of ints, got {type(value).__name__}"
    )


def conv2d(
    x: Tensor,
    weight: Tensor,
    bias: Tensor | None = None,
    stride: int | tuple[int, int] | list[int] = 1,
    padding: int | tuple[int, int] | tuple[int, int, int, int] | list[int] = 0,
    dilation: int | tuple[int, int] | list[int] = 1,
    groups: int = 1,
) -> Tensor:
    """Grouped 2D convolution with asymmetric padding, independent stride/dilation, and autograd."""
    if not isinstance(x, Tensor):
        raise ValueError(f"x must be a Tensor, got {type(x).__name__}")
    if not isinstance(weight, Tensor):
        raise ValueError(f"weight must be a Tensor, got {type(weight).__name__}")
    if bias is not None and not isinstance(bias, Tensor):
        raise ValueError(f"bias must be a Tensor or None, got {type(bias).__name__}")

    if x.ndim != 4:
        raise ValueError(f"x must be a 4D NCHW tensor, got shape {x.shape} (ndim={x.ndim})")
    if weight.ndim != 4:
        raise ValueError(f"weight must be a 4D OIHW tensor, got shape {weight.shape} (ndim={weight.ndim})")
    if bias is not None and bias.ndim != 1:
        raise ValueError(f"bias must be a 1D tensor, got shape {bias.shape} (ndim={bias.ndim})")

    n_batch, c_in, h_in, w_in = x.shape
    c_out, c_in_per_group_w, k_h, k_w = weight.shape

    if n_batch <= 0 or c_in <= 0 or h_in <= 0 or w_in <= 0:
        raise ValueError(f"All dimensions of x must be positive, got shape {x.shape}")
    if c_out <= 0 or c_in_per_group_w <= 0 or k_h <= 0 or k_w <= 0:
        raise ValueError(f"All dimensions of weight must be positive, got shape {weight.shape}")

    if not _is_strict_int(groups) or groups < 1:
        raise ValueError(f"groups must be a strict int >= 1, got {groups!r}")

    s_h, s_w = _normalize_conv_pair(stride, "stride", min_value=1)
    d_h, d_w = _normalize_conv_pair(dilation, "dilation", min_value=1)
    pad_top, pad_bottom, pad_left, pad_right = _normalize_conv_padding(padding)

    if c_in % groups != 0:
        raise ValueError(f"C_in ({c_in}) must be divisible by groups ({groups})")
    if c_out % groups != 0:
        raise ValueError(f"C_out ({c_out}) must be divisible by groups ({groups})")

    c_in_per_group = c_in // groups
    c_out_per_group = c_out // groups

    if c_in_per_group_w != c_in_per_group:
        raise ValueError(
            f"weight.shape[1] ({c_in_per_group_w}) must equal C_in // groups ({c_in} // {groups} = {c_in_per_group})"
        )
    if bias is not None and bias.shape[0] != c_out:
        raise ValueError(f"bias.shape[0] ({bias.shape[0]}) must equal C_out ({c_out})")

    eff_kh = d_h * (k_h - 1) + 1
    eff_kw = d_w * (k_w - 1) + 1
    padded_h = h_in + pad_top + pad_bottom
    padded_w = w_in + pad_left + pad_right
    if padded_h < eff_kh or padded_w < eff_kw:
        raise ValueError(
            f"Effective kernel size ({eff_kh}, {eff_kw}) exceeds padded input size ({padded_h}, {padded_w})"
        )

    h_out = (padded_h - eff_kh) // s_h + 1
    w_out = (padded_w - eff_kw) // s_w + 1
    if h_out <= 0 or w_out <= 0:
        raise ValueError(f"Computed output spatial dimensions must be positive, got ({h_out}, {w_out})")

    req = x.requires_grad or weight.requires_grad or (bias is not None and bias.requires_grad)

    x_data = list(x.data) if req else x.data
    w_data = list(weight.data) if req else weight.data
    b_data = bias.data if bias is not None else None

    x_c_stride = h_in * w_in
    x_n_stride = c_in * x_c_stride
    w_ci_stride = k_h * k_w
    w_co_stride = c_in_per_group * w_ci_stride
    y_c_stride = h_out * w_out
    y_n_stride = c_out * y_c_stride

    valid_h: list[list[tuple[int, int]]] = [
        [
            (kh * k_w, ih * w_in)
            for kh in range(k_h)
            if 0 <= (ih := oh * s_h - pad_top + kh * d_h) < h_in
        ]
        for oh in range(h_out)
    ]
    valid_w: list[list[tuple[int, int]]] = [
        [
            (kw, iw)
            for kw in range(k_w)
            if 0 <= (iw := ow * s_w - pad_left + kw * d_w) < w_in
        ]
        for ow in range(w_out)
    ]
    valid_spatial: list[list[tuple[int, int]]] = [
        [(kh_off + kw, ih_off + iw) for kh_off, ih_off in pairs_h for kw, iw in pairs_w]
        for pairs_h in valid_h
        for pairs_w in valid_w
    ]

    out_data = [0.0] * (n_batch * y_n_stride)

    for n in range(n_batch):
        x_n_base = n * x_n_stride
        y_n_base = n * y_n_stride
        for g in range(groups):
            x_g_base = x_n_base + (g * c_in_per_group) * x_c_stride
            co_base = g * c_out_per_group
            for co_local in range(c_out_per_group):
                co = co_base + co_local
                w_co_base = co * w_co_stride
                y_co_base = y_n_base + co * y_c_stride
                b_val = b_data[co] if b_data is not None else 0.0
                for out_pos, sp_pairs in enumerate(valid_spatial):
                    acc = b_val
                    if sp_pairs:
                        for ci_local in range(c_in_per_group):
                            x_ch_base = x_g_base + ci_local * x_c_stride
                            w_ch_base = w_co_base + ci_local * w_ci_stride
                            for w_sp, x_sp in sp_pairs:
                                acc += x_data[x_ch_base + x_sp] * w_data[w_ch_base + w_sp]
                    out_data[y_co_base + out_pos] = _clean_zero(acc)

    if not req:
        return Tensor(out_data, shape=(n_batch, c_out, h_out, w_out), requires_grad=False, _op="conv2d")

    def _bwd(g_out: list[float]) -> list[tuple[Tensor, list[float] | None]]:
        need_x = x.requires_grad
        need_w = weight.requires_grad
        need_b = bias is not None and bias.requires_grad

        grad_x: list[float] | None = [0.0] * len(x_data) if need_x else None
        grad_w: list[float] | None = [0.0] * len(w_data) if need_w else None
        grad_b: list[float] | None = [0.0] * c_out if need_b else None

        if grad_b is not None:
            for n in range(n_batch):
                y_n_base = n * y_n_stride
                for co in range(c_out):
                    start = y_n_base + co * y_c_stride
                    grad_b[co] += sum(g_out[start : start + y_c_stride])

        if grad_x is not None or grad_w is not None:
            for n in range(n_batch):
                x_n_base = n * x_n_stride
                y_n_base = n * y_n_stride
                for g in range(groups):
                    x_g_base = x_n_base + (g * c_in_per_group) * x_c_stride
                    co_base = g * c_out_per_group
                    for co_local in range(c_out_per_group):
                        co = co_base + co_local
                        w_co_base = co * w_co_stride
                        y_co_base = y_n_base + co * y_c_stride
                        for out_pos, sp_pairs in enumerate(valid_spatial):
                            if not sp_pairs:
                                continue
                            go = g_out[y_co_base + out_pos]
                            if go == 0.0:
                                continue
                            for ci_local in range(c_in_per_group):
                                x_ch_base = x_g_base + ci_local * x_c_stride
                                w_ch_base = w_co_base + ci_local * w_ci_stride
                                if grad_x is not None and grad_w is not None:
                                    for w_sp, x_sp in sp_pairs:
                                        x_idx = x_ch_base + x_sp
                                        w_idx = w_ch_base + w_sp
                                        grad_x[x_idx] += go * w_data[w_idx]
                                        grad_w[w_idx] += go * x_data[x_idx]
                                elif grad_x is not None:
                                    for w_sp, x_sp in sp_pairs:
                                        grad_x[x_ch_base + x_sp] += go * w_data[w_ch_base + w_sp]
                                else:
                                    assert grad_w is not None
                                    for w_sp, x_sp in sp_pairs:
                                        grad_w[w_ch_base + w_sp] += go * x_data[x_ch_base + x_sp]

        if grad_x is not None:
            grad_x = [_clean_zero(v) for v in grad_x]
        if grad_w is not None:
            grad_w = [_clean_zero(v) for v in grad_w]
        if grad_b is not None:
            grad_b = [_clean_zero(v) for v in grad_b]

        if bias is not None:
            return [(x, grad_x), (weight, grad_w), (bias, grad_b)]
        return [(x, grad_x), (weight, grad_w)]

    prev: tuple[Tensor, ...] = (x, weight, bias) if bias is not None else (x, weight)
    return Tensor(
        out_data,
        shape=(n_batch, c_out, h_out, w_out),
        requires_grad=True,
        _prev=prev,
        _backward=_bwd,
        _op="conv2d",
    )


def _build_env(tensor_specs: dict[str, Any]) -> dict[str, Tensor]:
    env: dict[str, Tensor] = {}
    for name, spec in tensor_specs.items():
        if not isinstance(spec, dict) or "data" not in spec:
            raise ValueError(f"Tensor spec for {name!r} must be a dict with 'data'")
        env[name] = Tensor(
            data=spec["data"],
            shape=spec.get("shape"),
            requires_grad=spec.get("requires_grad", False),
        )
    return env


def _resolve_operand(env: dict[str, Tensor], ref: Any) -> Tensor | float:
    if isinstance(ref, str):
        if ref not in env:
            raise ValueError(f"Unknown tensor reference: {ref!r}")
        return env[ref]
    if _is_real_number(ref):
        return float(ref)
    raise ValueError(f"Invalid operand reference: {ref!r}")


def _execute_op(env: dict[str, Tensor], op_spec: dict[str, Any]) -> None:
    op = op_spec.get("op")
    out_name = op_spec.get("out")
    if not isinstance(out_name, str) or not out_name:
        raise ValueError("Each op must specify a non-empty string 'out'")

    if op == "conv2d":
        x_ref = op_spec.get("x")
        if not isinstance(x_ref, str) or x_ref not in env:
            raise ValueError(f"Unknown or invalid conv2d 'x' tensor reference: {x_ref!r}")
        w_ref = op_spec.get("weight")
        if not isinstance(w_ref, str) or w_ref not in env:
            raise ValueError(f"Unknown or invalid conv2d 'weight' tensor reference: {w_ref!r}")
        bias_ref = op_spec.get("bias")
        if bias_ref is None:
            bias = None
        else:
            if not isinstance(bias_ref, str) or bias_ref not in env:
                raise ValueError(f"Unknown or invalid conv2d 'bias' tensor reference: {bias_ref!r}")
            bias = env[bias_ref]
        env[out_name] = conv2d(
            x=env[x_ref],
            weight=env[w_ref],
            bias=bias,
            stride=op_spec.get("stride", 1),
            padding=op_spec.get("padding", 0),
            dilation=op_spec.get("dilation", 1),
            groups=op_spec.get("groups", 1),
        )
    elif op == "add":
        lhs = _resolve_operand(env, op_spec["a"])
        rhs = _resolve_operand(env, op_spec["b"])
        env[out_name] = lhs.add(rhs) if isinstance(lhs, Tensor) else rhs.add(lhs)  # type: ignore[union-attr]
    elif op == "sub":
        lhs = _resolve_operand(env, op_spec["a"])
        rhs = _resolve_operand(env, op_spec["b"])
        if not isinstance(lhs, Tensor):
            raise ValueError("Left operand of sub must be a tensor")
        env[out_name] = lhs.sub(rhs)
    elif op == "mul":
        lhs = _resolve_operand(env, op_spec["a"])
        rhs = _resolve_operand(env, op_spec["b"])
        env[out_name] = lhs.mul(rhs) if isinstance(lhs, Tensor) else rhs.mul(lhs)  # type: ignore[union-attr]
    elif op == "relu":
        env[out_name] = env[op_spec["x"]].relu()
    elif op == "sum":
        env[out_name] = env[op_spec["x"]].sum()
    elif op == "reshape":
        env[out_name] = env[op_spec["x"]].reshape(op_spec["shape"])
    else:
        raise ValueError(f"Unsupported op: {op!r}")


def run(payload: dict[str, Any]) -> dict[str, Any]:
    """Execute a mini-autograd workload and return outputs and gradients (or structured ValueError)."""
    if not isinstance(payload, dict):
        return {"status": "error", "error_type": "ValueError", "error": "payload must be a dict"}
    try:
        tensor_specs = payload.get("tensors", {})
        if not isinstance(tensor_specs, dict):
            raise ValueError("payload['tensors'] must be a dict")
        env = _build_env(tensor_specs)

        ops = payload.get("ops", [])
        if not isinstance(ops, list):
            raise ValueError("payload['ops'] must be a list")
        for op_spec in ops:
            if not isinstance(op_spec, dict):
                raise ValueError("Each entry in payload['ops'] must be a dict")
            _execute_op(env, op_spec)

        bwd_spec = payload.get("backward")
        if bwd_spec is not None:
            steps = bwd_spec if isinstance(bwd_spec, list) else [bwd_spec]
            for step in steps:
                if not isinstance(step, dict):
                    raise ValueError("backward step must be a dict")
                if step.get("zero_grad", False):
                    for tensor in env.values():
                        tensor.zero_grad()
                target_name = step["target"]
                if target_name not in env:
                    raise ValueError(f"Unknown backward target: {target_name!r}")
                env[target_name].backward(step.get("grad_output"))

        output_names = payload.get("outputs")
        if output_names is None:
            output_names = [ops[-1]["out"]] if ops else list(tensor_specs.keys())
        grad_names = payload.get("grad_names")
        if grad_names is None:
            grad_names = list(tensor_specs.keys())

        outputs: dict[str, Any] = {}
        for name in output_names:
            t = env[name]
            outputs[name] = {"shape": list(t.shape), "data": [_clean_zero(v) for v in t.data]}

        grads: dict[str, Any] = {}
        for name in grad_names:
            t = env[name]
            if t.grad is None:
                grads[name] = None
            else:
                grads[name] = {"shape": list(t.shape), "data": [_clean_zero(v) for v in t.grad]}

        return {"status": "ok", "outputs": outputs, "grads": grads}
    except ValueError as exc:
        return {"status": "error", "error_type": "ValueError", "error": str(exc)}


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python3 engine.py <workload.json>")
    payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    print(json.dumps(run(payload), indent=2))


if __name__ == "__main__":
    main()
