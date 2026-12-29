#!/usr/bin/env python3
"""Mini pure-Python autograd Tensor framework (reference solution for Order #22596 / Bid #87402).

Provides the core Tensor class with reverse-mode automatic differentiation
(add, sub, mul, relu, sum, reshape, backward, zero_grad), full grouped 2D
convolution `conv2d` with asymmetric padding, independent stride/dilation,
strict channel/dimension validation, exact analytic input/weight/bias gradients,
and the JSON graph runner entrypoint `run(payload)`.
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


def _normalize_pair(value: Any, name: str, min_val: int = 1) -> tuple[int, int]:
    """Normalize an int or 2-tuple/list of ints into (h_val, w_val) with strict validation."""
    if _is_strict_int(value):
        v_h, v_w = value, value
    elif isinstance(value, (tuple, list)) and len(value) == 2 and all(_is_strict_int(v) for v in value):
        v_h, v_w = value[0], value[1]
    else:
        raise ValueError(f"{name} must be an int or a 2-tuple of ints >= {min_val}, got {value!r}")
    if v_h < min_val or v_w < min_val:
        raise ValueError(f"{name} values must be >= {min_val}, got {(v_h, v_w)}")
    return v_h, v_w


def _normalize_padding(padding: Any) -> tuple[int, int, int, int]:
    """Normalize padding into (pad_top, pad_bottom, pad_left, pad_right) with strict validation."""
    if _is_strict_int(padding):
        pad_top = pad_bottom = pad_left = pad_right = padding
    elif isinstance(padding, (tuple, list)) and len(padding) == 2 and all(_is_strict_int(v) for v in padding):
        pad_top = pad_bottom = padding[0]
        pad_left = pad_right = padding[1]
    elif isinstance(padding, (tuple, list)) and len(padding) == 4 and all(_is_strict_int(v) for v in padding):
        pad_top, pad_bottom = padding[0], padding[1]
        pad_left, pad_right = padding[2], padding[3]
    else:
        raise ValueError(f"padding must be an int, 2-tuple, or 4-tuple of non-negative ints, got {padding!r}")
    if pad_top < 0 or pad_bottom < 0 or pad_left < 0 or pad_right < 0:
        raise ValueError(f"padding values must be >= 0, got {(pad_top, pad_bottom, pad_left, pad_right)}")
    return pad_top, pad_bottom, pad_left, pad_right


def _validate_conv2d_args(
    x: Tensor,
    weight: Tensor,
    bias: Tensor | None,
    stride: Any,
    padding: Any,
    dilation: Any,
    groups: Any,
) -> tuple[
    tuple[int, int, int, int],
    tuple[int, int, int, int],
    tuple[int, int],
    tuple[int, int, int, int],
    tuple[int, int],
    int,
    int,
    int,
]:
    """Validate all tensor ranks, shapes, groups, stride, padding, dilation, and output spatial size."""
    if not isinstance(x, Tensor):
        raise ValueError(f"x must be a Tensor, got {type(x).__name__}")
    if not isinstance(weight, Tensor):
        raise ValueError(f"weight must be a Tensor, got {type(weight).__name__}")
    if bias is not None and not isinstance(bias, Tensor):
        raise ValueError(f"bias must be a Tensor or None, got {type(bias).__name__}")

    if x.ndim != 4:
        raise ValueError(f"x must be a 4D NCHW tensor, got {x.ndim}D shape {x.shape}")
    if weight.ndim != 4:
        raise ValueError(f"weight must be a 4D OIHW tensor, got {weight.ndim}D shape {weight.shape}")
    if bias is not None and bias.ndim != 1:
        raise ValueError(f"bias must be a 1D tensor, got {bias.ndim}D shape {bias.shape}")

    n_batch, c_in, h_in, w_in = x.shape
    c_out, c_in_w, k_h, k_w = weight.shape
    if min(n_batch, c_in, h_in, w_in, c_out, c_in_w, k_h, k_w) <= 0:
        raise ValueError(f"All input and weight dimensions must be > 0, got x={x.shape}, weight={weight.shape}")

    if not _is_strict_int(groups) or groups < 1:
        raise ValueError(f"groups must be a positive int >= 1, got {groups!r}")

    s_h, s_w = _normalize_pair(stride, "stride", min_val=1)
    d_h, d_w = _normalize_pair(dilation, "dilation", min_val=1)
    pad_top, pad_bottom, pad_left, pad_right = _normalize_padding(padding)

    if c_in % groups != 0:
        raise ValueError(f"C_in ({c_in}) must be divisible by groups ({groups})")
    if c_out % groups != 0:
        raise ValueError(f"C_out ({c_out}) must be divisible by groups ({groups})")

    c_in_per_group = c_in // groups
    if c_in_w != c_in_per_group:
        raise ValueError(f"weight.shape[1] ({c_in_w}) must equal C_in // groups ({c_in_per_group})")
    if bias is not None and bias.shape[0] != c_out:
        raise ValueError(f"bias.shape[0] ({bias.shape[0]}) must equal C_out ({c_out})")

    eff_kh = d_h * (k_h - 1) + 1
    eff_kw = d_w * (k_w - 1) + 1
    h_out = (h_in + pad_top + pad_bottom - d_h * (k_h - 1) - 1) // s_h + 1
    w_out = (w_in + pad_left + pad_right - d_w * (k_w - 1) - 1) // s_w + 1
    if h_out <= 0 or w_out <= 0 or (h_in + pad_top + pad_bottom) < eff_kh or (w_in + pad_left + pad_right) < eff_kw:
        raise ValueError(
            f"Effective kernel ({eff_kh}, {eff_kw}) exceeds padded input "
            f"({h_in + pad_top + pad_bottom}, {w_in + pad_left + pad_right}), yielding ({h_out}, {w_out})"
        )

    return (
        (n_batch, c_in, h_in, w_in),
        (c_out, c_in_w, k_h, k_w),
        (s_h, s_w),
        (pad_top, pad_bottom, pad_left, pad_right),
        (d_h, d_w),
        groups,
        h_out,
        w_out,
    )


def _conv2d_forward(
    x_data: list[float],
    w_data: list[float],
    b_data: list[float] | None,
    x_shape: tuple[int, int, int, int],
    w_shape: tuple[int, int, int, int],
    strides: tuple[int, int],
    pads: tuple[int, int, int, int],
    dilations: tuple[int, int],
    groups: int,
    h_out: int,
    w_out: int,
) -> list[float]:
    n_batch, c_in, h_in, w_in = x_shape
    c_out, c_in_g, k_h, k_w = w_shape
    s_h, s_w = strides
    pad_top, _pad_bottom, pad_left, _pad_right = pads
    d_h, d_w = dilations
    c_out_g = c_out // groups

    x_c_stride = h_in * w_in
    x_n_stride = c_in * x_c_stride
    w_ci_stride = k_h * k_w
    w_co_stride = c_in_g * w_ci_stride
    o_c_stride = h_out * w_out
    o_n_stride = c_out * o_c_stride

    out_data = [0.0] * (n_batch * o_n_stride)
    for n in range(n_batch):
        x_n_base = n * x_n_stride
        o_n_base = n * o_n_stride
        for g in range(groups):
            cin_base = g * c_in_g
            cout_base = g * c_out_g
            for co_local in range(c_out_g):
                co = cout_base + co_local
                b_val = b_data[co] if b_data is not None else 0.0
                w_co_base = co * w_co_stride
                o_nc_base = o_n_base + co * o_c_stride
                for oh in range(h_out):
                    ih_base = oh * s_h - pad_top
                    o_row_base = o_nc_base + oh * w_out
                    for ow in range(w_out):
                        iw_base = ow * s_w - pad_left
                        acc = b_val
                        for ci_local in range(c_in_g):
                            ci = cin_base + ci_local
                            x_nc_base = x_n_base + ci * x_c_stride
                            w_ci_base = w_co_base + ci_local * w_ci_stride
                            for kh in range(k_h):
                                ih = ih_base + kh * d_h
                                if 0 <= ih < h_in:
                                    x_row_base = x_nc_base + ih * w_in
                                    w_row_base = w_ci_base + kh * k_w
                                    for kw in range(k_w):
                                        iw = iw_base + kw * d_w
                                        if 0 <= iw < w_in:
                                            acc += x_data[x_row_base + iw] * w_data[w_row_base + kw]
                        out_data[o_row_base + ow] = _clean_zero(acc)
    return out_data


def _conv2d_backward(
    g_out: list[float],
    x_data: list[float],
    w_data: list[float],
    x_shape: tuple[int, int, int, int],
    w_shape: tuple[int, int, int, int],
    strides: tuple[int, int],
    pads: tuple[int, int, int, int],
    dilations: tuple[int, int],
    groups: int,
    h_out: int,
    w_out: int,
    need_x: bool,
    need_w: bool,
    need_b: bool,
) -> tuple[list[float] | None, list[float] | None, list[float] | None]:
    n_batch, c_in, h_in, w_in = x_shape
    c_out, c_in_g, k_h, k_w = w_shape
    s_h, s_w = strides
    pad_top, _pad_bottom, pad_left, _pad_right = pads
    d_h, d_w = dilations
    c_out_g = c_out // groups

    x_c_stride = h_in * w_in
    x_n_stride = c_in * x_c_stride
    w_ci_stride = k_h * k_w
    w_co_stride = c_in_g * w_ci_stride
    o_c_stride = h_out * w_out
    o_n_stride = c_out * o_c_stride

    grad_x: list[float] | None = [0.0] * len(x_data) if need_x else None
    grad_w: list[float] | None = [0.0] * len(w_data) if need_w else None
    grad_b: list[float] | None = [0.0] * c_out if need_b else None

    for n in range(n_batch):
        x_n_base = n * x_n_stride
        o_n_base = n * o_n_stride
        for g in range(groups):
            cin_base = g * c_in_g
            cout_base = g * c_out_g
            for co_local in range(c_out_g):
                co = cout_base + co_local
                o_nc_base = o_n_base + co * o_c_stride
                w_co_base = co * w_co_stride
                b_acc = 0.0
                for oh in range(h_out):
                    ih_base = oh * s_h - pad_top
                    o_row_base = o_nc_base + oh * w_out
                    for ow in range(w_out):
                        go = g_out[o_row_base + ow]
                        if need_b:
                            b_acc += go
                        if not need_x and not need_w:
                            continue
                        iw_base = ow * s_w - pad_left
                        for ci_local in range(c_in_g):
                            ci = cin_base + ci_local
                            x_nc_base = x_n_base + ci * x_c_stride
                            w_ci_base = w_co_base + ci_local * w_ci_stride
                            for kh in range(k_h):
                                ih = ih_base + kh * d_h
                                if 0 <= ih < h_in:
                                    x_row_base = x_nc_base + ih * w_in
                                    w_row_base = w_ci_base + kh * k_w
                                    for kw in range(k_w):
                                        iw = iw_base + kw * d_w
                                        if 0 <= iw < w_in:
                                            x_idx = x_row_base + iw
                                            w_idx = w_row_base + kw
                                            if grad_x is not None:
                                                grad_x[x_idx] += go * w_data[w_idx]
                                            if grad_w is not None:
                                                grad_w[w_idx] += go * x_data[x_idx]
                if grad_b is not None:
                    grad_b[co] += b_acc

    if grad_x is not None:
        grad_x = [_clean_zero(v) for v in grad_x]
    if grad_w is not None:
        grad_w = [_clean_zero(v) for v in grad_w]
    if grad_b is not None:
        grad_b = [_clean_zero(v) for v in grad_b]
    return grad_x, grad_w, grad_b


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
    x_shape, w_shape, strides, pads, dilations, norm_groups, h_out, w_out = _validate_conv2d_args(
        x, weight, bias, stride, padding, dilation, groups
    )
    out_data = _conv2d_forward(
        x.data,
        weight.data,
        None if bias is None else bias.data,
        x_shape,
        w_shape,
        strides,
        pads,
        dilations,
        norm_groups,
        h_out,
        w_out,
    )
    req = x.requires_grad or weight.requires_grad or (bias is not None and bias.requires_grad)
    prev: tuple[Tensor, ...] = (x, weight, bias) if bias is not None else (x, weight)

    def _bwd(g_out: list[float]) -> list[tuple[Tensor, list[float] | None]]:
        gx, gw, gb = _conv2d_backward(
            g_out,
            x.data,
            weight.data,
            x_shape,
            w_shape,
            strides,
            pads,
            dilations,
            norm_groups,
            h_out,
            w_out,
            need_x=x.requires_grad,
            need_w=weight.requires_grad,
            need_b=(bias is not None and bias.requires_grad),
        )
        contribs: list[tuple[Tensor, list[float] | None]] = [(x, gx), (weight, gw)]
        if bias is not None:
            contribs.append((bias, gb))
        return contribs

    return Tensor(
        out_data,
        shape=(x_shape[0], w_shape[0], h_out, w_out),
        requires_grad=req,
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
        x = env[op_spec["x"]]
        weight = env[op_spec["weight"]]
        bias_ref = op_spec.get("bias")
        bias = None if bias_ref is None else env[bias_ref]
        env[out_name] = conv2d(
            x=x,
            weight=weight,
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
