#!/usr/bin/env python3
"""50 hidden benchmark cases for Order #22596 (Bid #87402): Grouped Conv2D Autograd.

Categories (aligned with Bid #87402 100-pt rubric):
- core (22 cases, 40 pts): Canonical Bid #87402 2-group 1x1 example, standard/pointwise/
  odd & even kernels, asymmetric 4-tuple & 2-tuple padding, independent stride & dilation,
  depthwise & grouped conv, overlapping receptive regions, odd remainder zero-grad,
  multi-layer conv->relu->conv, residual skip, shared weights, and requires_grad gating.
- boundary_regression (28 cases, 20 pts): Extreme padding/dilation/single-pixel boundaries,
  repeated backward & zero_grad, frozen middle layer, bias-only grad, stress multi-group,
  13 strict ValueError validation cases, and 6 legacy baseline Tensor autograd regressions.
"""
from __future__ import annotations

from typing import Any


def _vals(count: int, seed: int) -> list[float]:
    """Deterministic pseudo-random float64 values bounded away from 0 to keep ReLU smooth."""
    out: list[float] = []
    state = (seed * 1103515245 + 12345) & 0x7FFFFFFF
    for _ in range(count):
        state = (state * 1103515245 + 12345) & 0x7FFFFFFF
        v = ((state % 2001) - 1000) / 500.0
        if abs(v) < 0.2:
            v = 0.3 if v >= 0.0 else -0.3
        out.append(round(v, 4))
    return out


def _single_conv_case(
    cid: str,
    category: str,
    x_shape: tuple[int, int, int, int],
    w_shape: tuple[int, int, int, int],
    seed: int,
    *,
    with_bias: bool = False,
    stride: Any = 1,
    padding: Any = 0,
    dilation: Any = 1,
    groups: Any = 1,
    x_req: bool = True,
    w_req: bool = True,
    b_req: bool = True,
    gradcheck: bool = True,
    export_map: bool = False,
    with_backward: bool = True,
    zero_grad_coords: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    n, c_in, h_in, w_in = x_shape
    c_out, c_in_w, k_h, k_w = w_shape
    tensors: dict[str, Any] = {
        "x": {"shape": list(x_shape), "data": _vals(n * c_in * h_in * w_in, seed), "requires_grad": x_req},
        "w": {"shape": list(w_shape), "data": _vals(c_out * c_in_w * k_h * k_w, seed + 1), "requires_grad": w_req},
    }
    op: dict[str, Any] = {
        "op": "conv2d",
        "out": "y",
        "x": "x",
        "weight": "w",
        "stride": stride,
        "padding": padding,
        "dilation": dilation,
        "groups": groups,
    }
    grad_names = ["x", "w"]
    if with_bias:
        tensors["b"] = {"shape": [c_out], "data": _vals(c_out, seed + 2), "requires_grad": b_req}
        op["bias"] = "b"
        grad_names.append("b")

    # Compute expected output length for deterministic upstream grad_output
    s_h, s_w = (stride, stride) if isinstance(stride, int) else (stride[0], stride[1])
    d_h, d_w = (dilation, dilation) if isinstance(dilation, int) else (dilation[0], dilation[1])
    if isinstance(padding, int):
        pt = pb = pl = pr = padding
    elif len(padding) == 2:
        pt = pb = padding[0]
        pl = pr = padding[1]
    else:
        pt, pb, pl, pr = padding
    h_out = (h_in + pt + pb - d_h * (k_h - 1) - 1) // s_h + 1
    w_out = (w_in + pl + pr - d_w * (k_w - 1) - 1) // s_w + 1
    out_numel = n * c_out * h_out * w_out

    payload: dict[str, Any] = {
        "tensors": tensors,
        "ops": [op],
        "outputs": ["y"],
        "grad_names": grad_names,
    }
    if with_backward:
        payload["backward"] = {"target": "y", "grad_output": _vals(out_numel, seed + 3)}

    case: dict[str, Any] = {
        "id": cid,
        "category": category,
        "workload": payload,
        "gradcheck": gradcheck and with_backward,
        "export_map": export_map,
    }
    if zero_grad_coords:
        case["zero_grad_coords"] = zero_grad_coords
    return case


def _err_case(
    cid: str,
    x_shape: list[int],
    w_shape: list[int],
    *,
    bias_shape: list[int] | None = None,
    stride: Any = 1,
    padding: Any = 0,
    dilation: Any = 1,
    groups: Any = 1,
) -> dict[str, Any]:
    def _prod(s: list[int]) -> int:
        p = 1
        for d in s:
            p *= d
        return p

    tensors: dict[str, Any] = {
        "x": {"shape": x_shape, "data": [1.0] * _prod(x_shape), "requires_grad": True},
        "w": {"shape": w_shape, "data": [1.0] * _prod(w_shape), "requires_grad": True},
    }
    op: dict[str, Any] = {
        "op": "conv2d",
        "out": "y",
        "x": "x",
        "weight": "w",
        "stride": stride,
        "padding": padding,
        "dilation": dilation,
        "groups": groups,
    }
    if bias_shape is not None:
        tensors["b"] = {"shape": bias_shape, "data": [0.5] * _prod(bias_shape), "requires_grad": True}
        op["bias"] = "b"
    return {
        "id": cid,
        "category": "boundary_regression",
        "expect_error": True,
        "gradcheck": False,
        "workload": {"tensors": tensors, "ops": [op], "outputs": ["y"]},
    }


def _build_cases() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []

    # =========================================================================
    # CORE BEHAVIOR (22 cases, 40 pts)
    # =========================================================================

    # 1. Mandatory Bid #87402 canonical example: 2-channel, 2 groups, 1x1 weights [2, 3], input [4, 5] -> [8, 15], dx=[2, 3]
    cases.append(
        {
            "id": "core_01_bid87402_canonical_2group_1x1_4_5_weights_2_3",
            "category": "core",
            "gradcheck": True,
            "export_map": True,
            "workload": {
                "tensors": {
                    "x": {"shape": [1, 2, 1, 1], "data": [4.0, 5.0], "requires_grad": True},
                    "w": {"shape": [2, 1, 1, 1], "data": [2.0, 3.0], "requires_grad": True},
                },
                "ops": [
                    {
                        "op": "conv2d",
                        "out": "y",
                        "x": "x",
                        "weight": "w",
                        "stride": 1,
                        "padding": 0,
                        "dilation": 1,
                        "groups": 2,
                    }
                ],
                "outputs": ["y"],
                "backward": {"target": "y", "grad_output": [1.0, 1.0]},
                "grad_names": ["x", "w"],
            },
        }
    )

    # 2. Standard 3x3 odd kernel, no bias, overlapping receptive regions
    cases.append(
        _single_conv_case(
            "core_02_standard_odd_3x3_overlapping_no_bias",
            "core",
            (1, 2, 4, 4),
            (2, 2, 3, 3),
            seed=102,
            with_bias=False,
            export_map=True,
        )
    )

    # 3. Standard even kernel 2x2 with bias and batch N=2
    cases.append(
        _single_conv_case(
            "core_03_standard_even_2x2_batch2_with_bias",
            "core",
            (2, 2, 3, 4),
            (3, 2, 2, 2),
            seed=103,
            with_bias=True,
        )
    )

    # 4. Rectangular odd/even kernel 3x2 with bias
    cases.append(
        _single_conv_case(
            "core_04_rectangular_odd_even_3x2_kernel",
            "core",
            (1, 2, 4, 4),
            (2, 2, 3, 2),
            seed=104,
            with_bias=True,
        )
    )

    # 5. Pointwise 1x1 multi-channel convolution
    cases.append(
        _single_conv_case(
            "core_05_pointwise_1x1_multi_channel_batch2",
            "core",
            (2, 4, 2, 3),
            (3, 4, 1, 1),
            seed=105,
            with_bias=True,
        )
    )

    # 6. Asymmetric 4-tuple padding: top/left heavy (2, 0, 1, 0)
    cases.append(
        _single_conv_case(
            "core_06_asymmetric_4tuple_pad_top_left_heavy",
            "core",
            (1, 2, 3, 3),
            (2, 2, 3, 3),
            seed=106,
            padding=[2, 0, 1, 0],
            with_bias=True,
            export_map=True,
        )
    )

    # 7. Asymmetric 4-tuple padding: bottom/right heavy (0, 2, 0, 3)
    cases.append(
        _single_conv_case(
            "core_07_asymmetric_4tuple_pad_bottom_right_heavy",
            "core",
            (1, 2, 3, 3),
            (2, 2, 3, 3),
            seed=107,
            padding=[0, 2, 0, 3],
            with_bias=False,
        )
    )

    # 8. Asymmetric 2-tuple padding (pad_h=2, pad_w=1) with 3x2 kernel
    cases.append(
        _single_conv_case(
            "core_08_asymmetric_2tuple_padding_2_1",
            "core",
            (1, 2, 3, 3),
            (2, 2, 3, 2),
            seed=108,
            padding=[2, 1],
            with_bias=True,
        )
    )

    # 9. Independent stride (2, 1) with asymmetric padding (1, 0, 0, 1)
    cases.append(
        _single_conv_case(
            "core_09_independent_stride_2_1_asym_pad",
            "core",
            (1, 2, 5, 4),
            (2, 2, 2, 2),
            seed=109,
            stride=[2, 1],
            padding=[1, 0, 0, 1],
        )
    )

    # 10. Independent stride (1, 3) with asymmetric padding (0, 1, 1, 0)
    cases.append(
        _single_conv_case(
            "core_10_independent_stride_1_3_asym_pad",
            "core",
            (1, 2, 3, 6),
            (2, 2, 2, 2),
            seed=110,
            stride=[1, 3],
            padding=[0, 1, 1, 0],
            with_bias=True,
        )
    )

    # 11. Independent dilation (2, 1) with 2x3 kernel
    cases.append(
        _single_conv_case(
            "core_11_independent_dilation_2_1",
            "core",
            (1, 2, 5, 4),
            (2, 2, 2, 3),
            seed=111,
            dilation=[2, 1],
            padding=0,
            export_map=True,
        )
    )

    # 12. Independent dilation (1, 2) with asymmetric 4-tuple padding
    cases.append(
        _single_conv_case(
            "core_12_independent_dilation_1_2_asym_pad",
            "core",
            (1, 2, 4, 5),
            (2, 2, 3, 2),
            seed=112,
            dilation=[1, 2],
            padding=[1, 0, 0, 2],
            with_bias=True,
        )
    )

    # 13. Depthwise convolution (groups == C_in == C_out == 3)
    cases.append(
        _single_conv_case(
            "core_13_depthwise_conv_groups_eq_cin",
            "core",
            (1, 3, 4, 4),
            (3, 1, 3, 2),
            seed=113,
            stride=[1, 2],
            padding=[1, 0, 1, 1],
            groups=3,
            with_bias=True,
            export_map=True,
        )
    )

    # 14. Depthwise channel multiplier (C_in=3, C_out=6, groups=3)
    cases.append(
        _single_conv_case(
            "core_14_depthwise_channel_multiplier_2x",
            "core",
            (1, 3, 3, 4),
            (6, 1, 2, 2),
            seed=114,
            groups=3,
            with_bias=True,
        )
    )

    # 15. Grouped convolution g=2 combining asymmetric 4-tuple pad + stride + dilation + bias
    cases.append(
        _single_conv_case(
            "core_15_grouped_g2_full_asym_stride_dilation",
            "core",
            (2, 4, 4, 5),
            (6, 2, 2, 2),
            seed=115,
            stride=[2, 1],
            padding=[1, 2, 0, 1],
            dilation=[2, 1],
            groups=2,
            with_bias=True,
            export_map=True,
        )
    )

    # 16. Grouped convolution g=3 asymmetric + dilated (no bias)
    cases.append(
        _single_conv_case(
            "core_16_grouped_g3_asym_dilated_no_bias",
            "core",
            (1, 6, 4, 5),
            (6, 2, 2, 2),
            seed=116,
            stride=[1, 2],
            padding=[0, 1, 2, 0],
            dilation=[1, 2],
            groups=3,
            with_bias=False,
        )
    )

    # 17. Odd input 5x5 with K=2x2 stride=(2,2) pad=0 -> row 4 and col 4 unvisited -> exact zero grad!
    unvisited_odd = []
    for c in range(2):
        for r in range(5):
            for col in range(5):
                if r == 4 or col == 4:
                    unvisited_odd.append((c * 25) + r * 5 + col)
    cases.append(
        _single_conv_case(
            "core_17_odd_input_remainder_pixels_zero_grad",
            "core",
            (1, 2, 5, 5),
            (2, 2, 2, 2),
            seed=117,
            stride=[2, 2],
            padding=0,
            with_bias=False,
            zero_grad_coords=[{"tensor": "x", "indices": unvisited_odd}],
        )
    )

    # 18. Multi-layer stacked DAG: conv2d(g=2, asym pad) -> relu -> conv2d(g=1, stride=(1,2), dil=(2,1)) -> weighted sum
    cases.append(
        {
            "id": "core_18_multilayer_conv_relu_conv_dag",
            "category": "core",
            "gradcheck": True,
            "export_map": False,
            "workload": {
                "tensors": {
                    "x": {"shape": [1, 4, 4, 4], "data": _vals(64, 118), "requires_grad": True},
                    "w1": {"shape": [4, 2, 2, 2], "data": _vals(32, 119), "requires_grad": True},
                    "b1": {"shape": [4], "data": [0.7, -0.6, 0.8, -0.5], "requires_grad": True},
                    "w2": {"shape": [2, 4, 2, 2], "data": _vals(32, 120), "requires_grad": True},
                    "b2": {"shape": [2], "data": [0.15, -0.25], "requires_grad": True},
                },
                "ops": [
                    {
                        "op": "conv2d",
                        "out": "h1",
                        "x": "x",
                        "weight": "w1",
                        "bias": "b1",
                        "stride": 1,
                        "padding": [1, 0, 0, 1],
                        "dilation": 1,
                        "groups": 2,
                    },
                    {"op": "relu", "out": "a1", "x": "h1"},
                    {
                        "op": "conv2d",
                        "out": "h2",
                        "x": "a1",
                        "weight": "w2",
                        "bias": "b2",
                        "stride": [1, 2],
                        "padding": 0,
                        "dilation": [2, 1],
                        "groups": 1,
                    },
                    {"op": "sum", "out": "loss", "x": "h2"},
                ],
                "outputs": ["h1", "h2", "loss"],
                "backward": {"target": "loss"},
                "grad_names": ["x", "w1", "b1", "w2", "b2"],
            },
        }
    )

    # 19. Residual skip connection: y = conv2d(x, w, b, pad=1, groups=2) + x -> x.grad accumulates both paths!
    cases.append(
        {
            "id": "core_19_residual_skip_grad_accumulation",
            "category": "core",
            "gradcheck": True,
            "workload": {
                "tensors": {
                    "x": {"shape": [1, 2, 3, 3], "data": _vals(18, 121), "requires_grad": True},
                    "w": {"shape": [2, 1, 3, 3], "data": _vals(18, 122), "requires_grad": True},
                    "b": {"shape": [2], "data": [0.25, -0.75], "requires_grad": True},
                },
                "ops": [
                    {
                        "op": "conv2d",
                        "out": "c",
                        "x": "x",
                        "weight": "w",
                        "bias": "b",
                        "padding": 1,
                        "groups": 2,
                    },
                    {"op": "add", "out": "y", "a": "c", "b": "x"},
                ],
                "outputs": ["y"],
                "backward": {"target": "y", "grad_output": _vals(18, 123)},
                "grad_names": ["x", "w", "b"],
            },
        }
    )

    # 20. Weight sharing across two branches: y = conv2d(x1, w, b, g=2) + conv2d(x2, w, b, g=2)
    cases.append(
        {
            "id": "core_20_shared_weights_two_branches",
            "category": "core",
            "gradcheck": True,
            "workload": {
                "tensors": {
                    "x1": {"shape": [1, 2, 3, 3], "data": _vals(18, 124), "requires_grad": True},
                    "x2": {"shape": [1, 2, 3, 3], "data": _vals(18, 125), "requires_grad": True},
                    "w": {"shape": [4, 1, 2, 2], "data": _vals(16, 126), "requires_grad": True},
                    "b": {"shape": [4], "data": [0.1, -0.2, 0.3, -0.4], "requires_grad": True},
                },
                "ops": [
                    {"op": "conv2d", "out": "y1", "x": "x1", "weight": "w", "bias": "b", "groups": 2},
                    {"op": "conv2d", "out": "y2", "x": "x2", "weight": "w", "bias": "b", "groups": 2},
                    {"op": "add", "out": "y", "a": "y1", "b": "y2"},
                ],
                "outputs": ["y"],
                "backward": {"target": "y", "grad_output": _vals(16, 127)},
                "grad_names": ["x1", "x2", "w", "b"],
            },
        }
    )

    # 21. Frozen weight & bias (requires_grad=False), trainable input x
    cases.append(
        _single_conv_case(
            "core_21_frozen_weight_and_bias_backprop_to_x",
            "core",
            (1, 2, 4, 4),
            (2, 1, 3, 3),
            seed=128,
            groups=2,
            padding=[1, 0, 0, 1],
            with_bias=True,
            x_req=True,
            w_req=False,
            b_req=False,
        )
    )

    # 22. Frozen input x (requires_grad=False), trainable weight & bias
    cases.append(
        _single_conv_case(
            "core_22_frozen_input_backprop_to_weight_and_bias",
            "core",
            (1, 2, 4, 4),
            (4, 1, 2, 2),
            seed=129,
            groups=2,
            stride=[2, 1],
            with_bias=True,
            x_req=False,
            w_req=True,
            b_req=True,
        )
    )

    # =========================================================================
    # BOUNDARY & REGRESSION (28 cases, 20 pts)
    # =========================================================================

    # 23. Exact 1x1 output pixel fit with dilation=(2,2) and asymmetric padding
    cases.append(
        _single_conv_case(
            "bound_01_single_output_pixel_exact_fit_dilated",
            "boundary_regression",
            (1, 2, 3, 2),
            (2, 2, 2, 2),
            seed=201,
            padding=[0, 0, 1, 0],
            dilation=[2, 2],
            with_bias=True,
        )
    )

    # 24. Padding larger than kernel (pure-bias output corners see only padded zeros)
    cases.append(
        _single_conv_case(
            "bound_02_padding_exceeds_kernel_pure_bias_corners",
            "boundary_regression",
            (1, 1, 2, 2),
            (2, 1, 2, 2),
            seed=202,
            padding=[3, 2, 2, 3],
            with_bias=True,
        )
    )

    # 25. All inputs requires_grad=False (forward-only, all grads None)
    cases.append(
        _single_conv_case(
            "bound_03_all_requires_grad_false_forward_only",
            "boundary_regression",
            (1, 4, 3, 3),
            (4, 2, 2, 2),
            seed=203,
            groups=2,
            with_bias=True,
            x_req=False,
            w_req=False,
            b_req=False,
            with_backward=False,
        )
    )

    # 26. Frozen middle conv layer propagates gradient to earlier trainable weight
    cases.append(
        {
            "id": "bound_04_frozen_second_layer_propagates_to_first_weight",
            "category": "boundary_regression",
            "gradcheck": True,
            "workload": {
                "tensors": {
                    "x": {"shape": [1, 2, 4, 4], "data": _vals(32, 204), "requires_grad": False},
                    "w1": {"shape": [2, 1, 2, 2], "data": _vals(8, 205), "requires_grad": True},
                    "w2": {"shape": [2, 2, 2, 2], "data": _vals(16, 206), "requires_grad": False},
                },
                "ops": [
                    {"op": "conv2d", "out": "h1", "x": "x", "weight": "w1", "groups": 2},
                    {"op": "conv2d", "out": "h2", "x": "h1", "weight": "w2", "groups": 1},
                ],
                "outputs": ["h2"],
                "backward": {"target": "h2", "grad_output": _vals(8, 207)},
                "grad_names": ["x", "w1", "w2"],
            },
        }
    )

    # 27. Repeated backward calls accumulate (+=) without zero_grad
    cases.append(
        {
            "id": "bound_05_repeated_backward_accumulates_grads",
            "category": "boundary_regression",
            "gradcheck": True,
            "workload": {
                "tensors": {
                    "x": {"shape": [1, 2, 3, 3], "data": _vals(18, 208), "requires_grad": True},
                    "w": {"shape": [2, 1, 2, 2], "data": _vals(8, 209), "requires_grad": True},
                    "b": {"shape": [2], "data": [0.4, -0.6], "requires_grad": True},
                },
                "ops": [{"op": "conv2d", "out": "y", "x": "x", "weight": "w", "bias": "b", "groups": 2}],
                "outputs": ["y"],
                "backward": [
                    {"target": "y", "grad_output": _vals(8, 210)},
                    {"target": "y", "grad_output": _vals(8, 211)},
                ],
                "grad_names": ["x", "w", "b"],
            },
        }
    )

    # 28. zero_grad resets accumulated gradient before second backward pass
    cases.append(
        {
            "id": "bound_06_zero_grad_resets_between_backwards",
            "category": "boundary_regression",
            "gradcheck": True,
            "workload": {
                "tensors": {
                    "x": {"shape": [1, 2, 3, 3], "data": _vals(18, 212), "requires_grad": True},
                    "w": {"shape": [2, 1, 2, 2], "data": _vals(8, 213), "requires_grad": True},
                },
                "ops": [{"op": "conv2d", "out": "y", "x": "x", "weight": "w", "groups": 2}],
                "outputs": ["y"],
                "backward": [
                    {"target": "y", "grad_output": _vals(8, 214)},
                    {"target": "y", "grad_output": _vals(8, 215), "zero_grad": True},
                ],
                "grad_names": ["x", "w"],
            },
        }
    )

    # 29. Dilated interior holes: H=5, W=5, K=2x2, dilation=(3,3), stride=(2,2) -> (oh=0,ow=0) visits only {0,3}x{0,3} -> rows/cols 1,2,4 zero-grad!
    hole_indices = []
    for r in range(5):
        for col in range(5):
            if r not in (0, 3) or col not in (0, 3):
                hole_indices.append(r * 5 + col)
    cases.append(
        _single_conv_case(
            "bound_07_dilated_interior_holes_zero_grad",
            "boundary_regression",
            (1, 1, 5, 5),
            (2, 1, 2, 2),
            seed=216,
            stride=[2, 2],
            dilation=[3, 3],
            padding=0,
            zero_grad_coords=[{"tensor": "x", "indices": hole_indices}],
        )
    )

    # 30. Only bias requires_grad=True (x and w frozen)
    cases.append(
        _single_conv_case(
            "bound_08_only_bias_requires_grad",
            "boundary_regression",
            (2, 2, 3, 3),
            (4, 1, 2, 2),
            seed=217,
            groups=2,
            with_bias=True,
            x_req=False,
            w_req=False,
            b_req=True,
        )
    )

    # 31. Large multi-group stress (N=2, C_in=8, C_out=12, groups=4, asym pad, stride, dilation, bias)
    cases.append(
        _single_conv_case(
            "bound_09_stress_n2_g4_asym_stride_dilation",
            "boundary_regression",
            (2, 8, 6, 7),
            (12, 2, 2, 3),
            seed=218,
            stride=[2, 2],
            padding=[1, 2, 2, 0],
            dilation=[2, 1],
            groups=4,
            with_bias=True,
            gradcheck=False,  # Large param count; analytic transpose oracle checks every single float
        )
    )

    # 32..44. 13 Strict ValueError validation cases covering every contract branch
    cases.append(_err_case("bound_10_err_x_rank_3d", [1, 2, 4], [2, 2, 2, 2]))
    cases.append(_err_case("bound_11_err_weight_rank_2d", [1, 2, 4, 4], [2, 2]))
    cases.append(_err_case("bound_12_err_bias_rank_2d", [1, 2, 4, 4], [2, 2, 2, 2], bias_shape=[2, 1]))
    cases.append(_err_case("bound_13_err_bias_len_mismatch", [1, 2, 4, 4], [2, 2, 2, 2], bias_shape=[3]))
    cases.append(_err_case("bound_14_err_cin_not_divisible_by_groups", [1, 5, 4, 4], [4, 2, 2, 2], groups=2))
    cases.append(_err_case("bound_15_err_cout_not_divisible_by_groups", [1, 4, 4, 4], [5, 2, 2, 2], groups=2))
    cases.append(_err_case("bound_16_err_weight_cin_per_group_mismatch", [1, 4, 4, 4], [4, 4, 2, 2], groups=2))
    cases.append(_err_case("bound_17_err_groups_zero", [1, 2, 4, 4], [2, 2, 2, 2], groups=0))
    cases.append(_err_case("bound_18_err_groups_bool_rejected", [1, 2, 4, 4], [2, 2, 2, 2], groups=True))
    cases.append(_err_case("bound_19_err_stride_zero_or_bool", [1, 2, 4, 4], [2, 2, 2, 2], stride=[1, 0]))
    cases.append(_err_case("bound_20_err_dilation_bool_rejected", [1, 2, 4, 4], [2, 2, 2, 2], dilation=[1, True]))
    cases.append(_err_case("bound_21_err_padding_bad_arity_3", [1, 2, 4, 4], [2, 2, 2, 2], padding=[1, 1, 1]))
    cases.append(_err_case("bound_22_err_padding_negative", [1, 2, 4, 4], [2, 2, 2, 2], padding=[0, -1, 0, 0]))
    cases.append(_err_case("bound_23_err_eff_kernel_exceeds_padded_input", [1, 2, 3, 3], [2, 2, 3, 3], dilation=2))
    cases.append(_err_case("bound_24_err_zero_spatial_dim_input", [1, 2, 0, 3], [2, 2, 2, 2]))

    # 45..50. 6 Legacy baseline Tensor autograd regressions (no conv2d; pass on starter too)
    cases.append(
        {
            "id": "reg_01_add_mul_sum_backward",
            "category": "boundary_regression",
            "gradcheck": False,
            "workload": {
                "tensors": {
                    "a": {"shape": [2, 2], "data": [1.5, -2.0, 3.0, 0.5], "requires_grad": True},
                    "b": {"shape": [2, 2], "data": [-1.0, 4.0, 2.0, -3.0], "requires_grad": True},
                },
                "ops": [
                    {"op": "mul", "out": "p", "a": "a", "b": "b"},
                    {"op": "add", "out": "q", "a": "p", "b": "a"},
                    {"op": "sum", "out": "loss", "x": "q"},
                ],
                "outputs": ["q", "loss"],
                "backward": {"target": "loss"},
                "grad_names": ["a", "b"],
            },
        }
    )
    cases.append(
        {
            "id": "reg_02_relu_subgradient_boundary",
            "category": "boundary_regression",
            "gradcheck": False,
            "workload": {
                "tensors": {"x": {"shape": [4], "data": [-3.0, 0.0, 0.25, 2.5], "requires_grad": True}},
                "ops": [{"op": "relu", "out": "y", "x": "x"}],
                "outputs": ["y"],
                "backward": {"target": "y", "grad_output": [2.0, 3.0, -1.5, 4.0]},
                "grad_names": ["x"],
            },
        }
    )
    cases.append(
        {
            "id": "reg_03_reshape_preserves_grad_flow",
            "category": "boundary_regression",
            "gradcheck": False,
            "workload": {
                "tensors": {"x": {"shape": [2, 3], "data": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], "requires_grad": True}},
                "ops": [
                    {"op": "reshape", "out": "r", "x": "x", "shape": [3, -1]},
                    {"op": "mul", "out": "s", "a": "r", "b": 2.5},
                    {"op": "sum", "out": "loss", "x": "s"},
                ],
                "outputs": ["r", "loss"],
                "backward": {"target": "loss"},
                "grad_names": ["x"],
            },
        }
    )
    cases.append(
        {
            "id": "reg_04_diamond_dag_grad_accumulation",
            "category": "boundary_regression",
            "gradcheck": False,
            "workload": {
                "tensors": {
                    "x": {"shape": [3], "data": [1.0, -2.0, 3.0], "requires_grad": True},
                    "w1": {"shape": [3], "data": [2.0, 0.5, -1.0], "requires_grad": True},
                    "w2": {"shape": [3], "data": [-3.0, 1.5, 4.0], "requires_grad": True},
                },
                "ops": [
                    {"op": "mul", "out": "b1", "a": "x", "b": "w1"},
                    {"op": "mul", "out": "b2", "a": "x", "b": "w2"},
                    {"op": "add", "out": "y", "a": "b1", "b": "b2"},
                    {"op": "sum", "out": "loss", "x": "y"},
                ],
                "outputs": ["loss"],
                "backward": {"target": "loss"},
                "grad_names": ["x", "w1", "w2"],
            },
        }
    )
    cases.append(
        {
            "id": "reg_05_frozen_operand_stays_none",
            "category": "boundary_regression",
            "gradcheck": False,
            "workload": {
                "tensors": {
                    "x": {"shape": [2], "data": [3.0, -5.0], "requires_grad": True},
                    "c": {"shape": [2], "data": [2.0, 4.0], "requires_grad": False},
                },
                "ops": [
                    {"op": "mul", "out": "y", "a": "x", "b": "c"},
                    {"op": "sum", "out": "loss", "x": "y"},
                ],
                "outputs": ["loss"],
                "backward": {"target": "loss"},
                "grad_names": ["x", "c"],
            },
        }
    )
    cases.append(
        {
            "id": "reg_06_scalar_sub_and_mul_broadcast",
            "category": "boundary_regression",
            "gradcheck": False,
            "workload": {
                "tensors": {"x": {"shape": [2, 2], "data": [1.0, 2.0, 3.0, 4.0], "requires_grad": True}},
                "ops": [
                    {"op": "mul", "out": "m", "a": "x", "b": 3.0},
                    {"op": "sub", "out": "s", "a": "m", "b": 1.5},
                    {"op": "sum", "out": "loss", "x": "s"},
                ],
                "outputs": ["s", "loss"],
                "backward": {"target": "loss"},
                "grad_names": ["x"],
            },
        }
    )

    return cases


CASES: list[dict[str, Any]] = _build_cases()
