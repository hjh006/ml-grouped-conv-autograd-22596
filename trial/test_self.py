#!/usr/bin/env python3
"""Comprehensive self-test suite for grouped conv2d autograd (Order #22596 / Bid #87402).

Uses Python 3.12 standard library only. Covers:
- Canonical Bid #87402 test (Python API, run(), CLI)
- Exact channel routing, zero cross-group leakage, and split-group equivalence
- Independent naive reference forward and exact transposed linear map (A^T g_out, B^T g_out)
- Central finite-difference gradient checks across diverse grouped/asymmetric/strided/dilated configs
- Boundary edge cases: remainder pixels, dilated holes, pure-padding outputs, no negative wrap-around, +0.0
- Complete requires_grad matrix and backpropagation through frozen intermediate layers
- Complex DAG accumulation (residual skips, stacked conv->relu->conv, shared weights, self-conv, repeated backward)
- Strict ValueError validation across all 10 specification rules (direct API and run())
- Multi-step JSON graph runner and determinism verification
"""
from __future__ import annotations

import json
import math
import random
import subprocess
import sys
import unittest
from pathlib import Path
from typing import Any, Callable

STARTER_DIR = Path(__file__).resolve().parent / "starter"
if str(STARTER_DIR) not in sys.path:
    sys.path.insert(0, str(STARTER_DIR))

import engine  # noqa: E402


def _rand_tensor(
    rng: random.Random,
    shape: tuple[int, ...],
    requires_grad: bool = True,
    low: float = -1.5,
    high: float = 1.5,
) -> engine.Tensor:
    size = engine.numel(shape)
    data = [rng.uniform(low, high) for _ in range(size)]
    return engine.Tensor(data, shape=shape, requires_grad=requires_grad)


def _naive_conv2d_forward(
    x: engine.Tensor,
    w: engine.Tensor,
    b: engine.Tensor | None,
    stride: tuple[int, int],
    padding: tuple[int, int, int, int],
    dilation: tuple[int, int],
    groups: int,
) -> tuple[tuple[int, int, int, int], list[float]]:
    """Independent direct 7-loop reference implementation using explicit bounds checks."""
    n_b, c_in, h_in, w_in = x.shape
    c_out, c_in_g, k_h, k_w = w.shape
    c_out_g = c_out // groups
    s_h, s_w = stride
    p_top, p_bot, p_left, p_right = padding
    d_h, d_w = dilation
    h_out = (h_in + p_top + p_bot - d_h * (k_h - 1) - 1) // s_h + 1
    w_out = (w_in + p_left + p_right - d_w * (k_w - 1) - 1) // s_w + 1

    out: list[float] = []
    for n in range(n_b):
        for co in range(c_out):
            g = co // c_out_g
            for oh in range(h_out):
                for ow in range(w_out):
                    acc = b.data[co] if b is not None else 0.0
                    for ci_local in range(c_in_g):
                        ci = g * c_in_g + ci_local
                        for kh in range(k_h):
                            ih = oh * s_h - p_top + kh * d_h
                            if ih < 0 or ih >= h_in:
                                continue
                            for kw in range(k_w):
                                iw = ow * s_w - p_left + kw * d_w
                                if iw < 0 or iw >= w_in:
                                    continue
                                x_idx = ((n * c_in + ci) * h_in + ih) * w_in + iw
                                w_idx = ((co * c_in_g + ci_local) * k_h + kh) * k_w + kw
                                acc += x.data[x_idx] * w.data[w_idx]
                    out.append(0.0 if acc == 0.0 else acc)
    return (n_b, c_out, h_out, w_out), out


def _central_finite_diff(
    fn: Callable[[list[engine.Tensor]], engine.Tensor],
    params: list[engine.Tensor],
    g_out: list[float],
    eps: float = 1e-6,
) -> list[list[float]]:
    """Compute central finite-difference gradients for scalar objective <fn(params), g_out>."""

    def scalar_loss(curr_params: list[engine.Tensor]) -> float:
        out = fn(curr_params)
        return sum(a * b for a, b in zip(out.data, g_out))

    num_grads: list[list[float]] = []
    for p_idx, param in enumerate(params):
        g_num: list[float] = []
        for elem_idx in range(len(param.data)):
            plus_params = [
                engine.Tensor(list(p.data), shape=p.shape, requires_grad=False) for p in params
            ]
            minus_params = [
                engine.Tensor(list(p.data), shape=p.shape, requires_grad=False) for p in params
            ]
            plus_params[p_idx].data[elem_idx] += eps
            minus_params[p_idx].data[elem_idx] -= eps
            l_plus = scalar_loss(plus_params)
            l_minus = scalar_loss(minus_params)
            g_num.append((l_plus - l_minus) / (2.0 * eps))
        num_grads.append(g_num)
    return num_grads


class TestConv2dCanonicalAndRouting(unittest.TestCase):
    def assertListClose(
        self, actual: list[float], expected: list[float], tol: float = 1e-6, msg: str = ""
    ) -> None:
        self.assertEqual(len(actual), len(expected), msg=msg)
        for idx, (a, e) in enumerate(zip(actual, expected)):
            self.assertLessEqual(
                abs(a - e),
                tol,
                msg=f"{msg} mismatch at index {idx}: actual={a!r}, expected={e!r}, diff={abs(a - e)!r}",
            )

    def test_01_canonical_bid_87402_api_run_and_cli(self) -> None:
        # Direct Python API
        x = engine.Tensor([4.0, 5.0], shape=(1, 2, 1, 1), requires_grad=True)
        w = engine.Tensor([2.0, 3.0], shape=(2, 1, 1, 1), requires_grad=True)
        y = engine.conv2d(x, w, bias=None, stride=1, padding=0, dilation=1, groups=2)
        self.assertEqual(y.shape, (1, 2, 1, 1))
        self.assertEqual(y.data, [8.0, 15.0])
        y.backward([1.0, 1.0])
        self.assertEqual(x.grad, [2.0, 3.0])
        self.assertEqual(w.grad, [4.0, 5.0])

        # JSON runner on sample.json
        sample_path = STARTER_DIR / "sample.json"
        payload = json.loads(sample_path.read_text(encoding="utf-8"))
        res = engine.run(payload)
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["outputs"]["y"], {"shape": [1, 2, 1, 1], "data": [8.0, 15.0]})
        self.assertEqual(res["grads"]["x"], {"shape": [1, 2, 1, 1], "data": [2.0, 3.0]})
        self.assertEqual(res["grads"]["w"], {"shape": [2, 1, 1, 1], "data": [4.0, 5.0]})

        # CLI execution
        proc = subprocess.run(
            [sys.executable, str(STARTER_DIR / "engine.py"), str(sample_path)],
            capture_output=True,
            text=True,
            check=True,
        )
        cli_out = json.loads(proc.stdout)
        self.assertEqual(cli_out, res)

    def test_02_zero_cross_group_leakage(self) -> None:
        rng = random.Random(22596)
        groups = 3
        c_in_g, c_out_g = 2, 3
        c_in, c_out = groups * c_in_g, groups * c_out_g
        n_b, h_in, w_in, k_h, k_w = 2, 4, 5, 2, 3

        x = _rand_tensor(rng, (n_b, c_in, h_in, w_in), requires_grad=True)
        w = _rand_tensor(rng, (c_out, c_in_g, k_h, k_w), requires_grad=True)
        b = _rand_tensor(rng, (c_out,), requires_grad=True)

        y = engine.conv2d(x, w, b, stride=(1, 2), padding=(1, 0, 1, 1), dilation=(1, 1), groups=groups)
        _, _, h_out, w_out = y.shape

        # Perturb ONLY group 1 input channels -> groups 0 and 2 outputs must be bitwise unchanged
        x_pert = engine.Tensor(list(x.data), shape=x.shape, requires_grad=False)
        for n in range(n_b):
            for ci in range(c_in_g, 2 * c_in_g):
                for ih in range(h_in):
                    for iw in range(w_in):
                        idx = ((n * c_in + ci) * h_in + ih) * w_in + iw
                        x_pert.data[idx] += 7.5
        y_pert = engine.conv2d(
            x_pert, w.detach(), b.detach(), stride=(1, 2), padding=(1, 0, 1, 1), dilation=(1, 1), groups=groups
        )
        for n in range(n_b):
            for co in range(c_out):
                g = co // c_out_g
                for oh in range(h_out):
                    for ow in range(w_out):
                        idx = ((n * c_out + co) * h_out + oh) * w_out + ow
                        if g != 1:
                            self.assertEqual(y_pert.data[idx], y.data[idx])

        # Upstream gradient nonzero ONLY on group 2 -> groups 0 and 1 input & weight grads must be exact 0.0
        g_out = [0.0] * y.numel()
        for n in range(n_b):
            for co in range(2 * c_out_g, 3 * c_out_g):
                for oh in range(h_out):
                    for ow in range(w_out):
                        idx = ((n * c_out + co) * h_out + oh) * w_out + ow
                        g_out[idx] = rng.uniform(-2.0, 2.0)
        y.backward(g_out)
        assert x.grad is not None and w.grad is not None and b.grad is not None
        for n in range(n_b):
            for ci in range(2 * c_in_g):
                for ih in range(h_in):
                    for iw in range(w_in):
                        idx = ((n * c_in + ci) * h_in + ih) * w_in + iw
                        self.assertEqual(x.grad[idx], 0.0)
        for co in range(2 * c_out_g):
            self.assertEqual(b.grad[co], 0.0)
            for ci_local in range(c_in_g):
                for kh in range(k_h):
                    for kw in range(k_w):
                        w_idx = ((co * c_in_g + ci_local) * k_h + kh) * k_w + kw
                        self.assertEqual(w.grad[w_idx], 0.0)

    def test_03_grouped_equals_split_independent_convs(self) -> None:
        rng = random.Random(101)
        groups = 4
        n_b, c_in_g, c_out_g, h_in, w_in, k_h, k_w = 2, 2, 3, 5, 4, 3, 2
        c_in, c_out = groups * c_in_g, groups * c_out_g
        stride = (2, 1)
        padding = (1, 2, 0, 1)
        dilation = (1, 2)

        x = _rand_tensor(rng, (n_b, c_in, h_in, w_in))
        w = _rand_tensor(rng, (c_out, c_in_g, k_h, k_w))
        b = _rand_tensor(rng, (c_out,))
        y = engine.conv2d(x, w, b, stride=stride, padding=padding, dilation=dilation, groups=groups)
        g_out = [rng.uniform(-1.0, 1.0) for _ in range(y.numel())]
        y.backward(g_out)

        _, _, h_out, w_out = y.shape
        x_nested = x.to_nested()
        w_nested = w.to_nested()
        b_nested = b.to_nested()
        y_nested = y.to_nested()
        xg_nested = x.grad_nested()
        wg_nested = w.grad_nested()
        bg_nested = b.grad_nested()
        go_nested = engine.unflatten(g_out, y.shape)

        for g in range(groups):
            xg_slice = engine.Tensor(
                [[x_nested[n][ci] for ci in range(g * c_in_g, (g + 1) * c_in_g)] for n in range(n_b)],
                requires_grad=True,
            )
            wg_slice = engine.Tensor(
                [w_nested[co] for co in range(g * c_out_g, (g + 1) * c_out_g)],
                requires_grad=True,
            )
            bg_slice = engine.Tensor(
                [b_nested[co] for co in range(g * c_out_g, (g + 1) * c_out_g)],
                requires_grad=True,
            )
            yg_slice = engine.conv2d(
                xg_slice, wg_slice, bg_slice, stride=stride, padding=padding, dilation=dilation, groups=1
            )
            go_slice = [
                [go_nested[n][co] for co in range(g * c_out_g, (g + 1) * c_out_g)] for n in range(n_b)
            ]
            yg_slice.backward(go_slice)

            expected_y = [
                [y_nested[n][co] for co in range(g * c_out_g, (g + 1) * c_out_g)] for n in range(n_b)
            ]
            expected_xg = [
                [xg_nested[n][ci] for ci in range(g * c_in_g, (g + 1) * c_in_g)] for n in range(n_b)
            ]
            expected_wg = [wg_nested[co] for co in range(g * c_out_g, (g + 1) * c_out_g)]
            expected_bg = [bg_nested[co] for co in range(g * c_out_g, (g + 1) * c_out_g)]

            self.assertListClose(yg_slice.data, engine.flatten_nested(expected_y)[0], tol=1e-12)
            assert xg_slice.grad is not None and wg_slice.grad is not None and bg_slice.grad is not None
            self.assertListClose(xg_slice.grad, engine.flatten_nested(expected_xg)[0], tol=1e-12)
            self.assertListClose(wg_slice.grad, engine.flatten_nested(expected_wg)[0], tol=1e-12)
            self.assertListClose(bg_slice.grad, engine.flatten_nested(expected_bg)[0], tol=1e-12)


class TestConv2dExactJacobianAndFiniteDiff(unittest.TestCase):
    def assertListClose(
        self, actual: list[float], expected: list[float], tol: float = 1e-6, msg: str = ""
    ) -> None:
        self.assertEqual(len(actual), len(expected), msg=msg)
        for idx, (a, e) in enumerate(zip(actual, expected)):
            self.assertLessEqual(
                abs(a - e),
                tol,
                msg=f"{msg} mismatch at index {idx}: actual={a!r}, expected={e!r}, diff={abs(a - e)!r}",
            )

    def test_04_exact_transposed_linear_map_and_adjoint_identity(self) -> None:
        """Verify grad_x == A^T g_out and grad_w == B^T g_out to ~1e-12 via explicit basis columns."""
        rng = random.Random(2026)
        configs = [
            # (x_shape, w_shape, stride, padding, dilation, groups)
            ((2, 4, 4, 5), (6, 2, 2, 3), (1, 2), (1, 2, 0, 1), (2, 1), 2),
            ((1, 3, 5, 4), (3, 1, 3, 2), (2, 2), (1, 1, 2, 0), (1, 2), 3),
            ((2, 3, 3, 3), (4, 3, 2, 2), (1, 1), (0, 1, 1, 0), (1, 1), 1),
        ]
        for cfg_idx, (x_shape, w_shape, stride, padding, dilation, groups) in enumerate(configs):
            x = _rand_tensor(rng, x_shape, requires_grad=True)
            w = _rand_tensor(rng, w_shape, requires_grad=True)
            y = engine.conv2d(x, w, bias=None, stride=stride, padding=padding, dilation=dilation, groups=groups)

            # Check against independent naive reference
            ref_shape, ref_data = _naive_conv2d_forward(x, w, None, stride, padding, dilation, groups)
            self.assertEqual(y.shape, ref_shape)
            self.assertListClose(y.data, ref_data, tol=1e-12, msg=f"cfg {cfg_idx} naive forward")

            g_out = [rng.uniform(-2.0, 2.0) for _ in range(y.numel())]
            y.backward(g_out)
            assert x.grad is not None and w.grad is not None

            # Adjoint inner product identity: <A x, g_out> == <x, A^T g_out> == <w, B^T g_out>
            lhs = sum(a * b for a, b in zip(y.data, g_out))
            rhs_x = sum(a * b for a, b in zip(x.data, x.grad))
            rhs_w = sum(a * b for a, b in zip(w.data, w.grad))
            self.assertAlmostEqual(lhs, rhs_x, places=11, msg=f"cfg {cfg_idx} adjoint x")
            self.assertAlmostEqual(lhs, rhs_w, places=11, msg=f"cfg {cfg_idx} adjoint w")

            # Exact A^T g_out by evaluating conv2d on each standard basis vector e_j of x
            at_g: list[float] = []
            w_det = w.detach()
            for j in range(x.numel()):
                e_data = [0.0] * x.numel()
                e_data[j] = 1.0
                col = engine.conv2d(
                    engine.Tensor(e_data, shape=x_shape, requires_grad=False),
                    w_det,
                    bias=None,
                    stride=stride,
                    padding=padding,
                    dilation=dilation,
                    groups=groups,
                ).data
                at_g.append(sum(c * g for c, g in zip(col, g_out)))
            self.assertListClose(x.grad, at_g, tol=1e-12, msg=f"cfg {cfg_idx} A^T g_out")

            # Exact B^T g_out by evaluating conv2d on each standard basis vector e_k of w
            bt_g: list[float] = []
            x_det = x.detach()
            for k in range(w.numel()):
                e_data = [0.0] * w.numel()
                e_data[k] = 1.0
                col = engine.conv2d(
                    x_det,
                    engine.Tensor(e_data, shape=w_shape, requires_grad=False),
                    bias=None,
                    stride=stride,
                    padding=padding,
                    dilation=dilation,
                    groups=groups,
                ).data
                bt_g.append(sum(c * g for c, g in zip(col, g_out)))
            self.assertListClose(w.grad, bt_g, tol=1e-12, msg=f"cfg {cfg_idx} B^T g_out")

    def test_05_central_finite_differences_matrix(self) -> None:
        """Central finite-difference checks across int/2-tuple/4-tuple padding, stride, dilation, groups, bias."""
        rng = random.Random(87402)
        cases: list[dict[str, Any]] = [
            # Canonical 1x1 grouped
            dict(x=(1, 2, 1, 1), w=(2, 1, 1, 1), bias=False, stride=1, padding=0, dilation=1, groups=2),
            # Standard conv with int padding & bias
            dict(x=(2, 3, 5, 5), w=(4, 3, 3, 3), bias=True, stride=1, padding=1, dilation=1, groups=1),
            # Depthwise conv with 2-tuple padding/stride/dilation
            dict(x=(2, 4, 6, 5), w=(4, 1, 3, 2), bias=True, stride=(2, 1), padding=(1, 2), dilation=(2, 1), groups=4),
            # Depthwise multiplier (C_out = 2 * C_in, groups = C_in)
            dict(x=(1, 3, 4, 4), w=(6, 1, 2, 2), bias=True, stride=[1, 2], padding=[0, 1], dilation=[1, 2], groups=3),
            # Asymmetric 4-tuple padding + non-square kernel + groups=2
            dict(
                x=(2, 4, 4, 5),
                w=(6, 2, 2, 3),
                bias=True,
                stride=(2, 2),
                padding=(2, 0, 1, 3),
                dilation=(1, 2),
                groups=2,
            ),
            # Asymmetric 4-list padding + heavy dilation + no bias
            dict(
                x=(1, 6, 5, 6),
                w=(3, 2, 2, 2),
                bias=False,
                stride=[2, 3],
                padding=[1, 2, 2, 0],
                dilation=[2, 2],
                groups=3,
            ),
            # 1x1 kernel with stride>1, dilation>1, asymmetric padding
            dict(
                x=(2, 4, 4, 4),
                w=(4, 2, 1, 1),
                bias=True,
                stride=(2, 2),
                padding=(1, 0, 0, 1),
                dilation=(3, 2),
                groups=2,
            ),
            # Pure-padding output regions (pad > kernel)
            dict(
                x=(1, 2, 2, 2),
                w=(2, 1, 2, 2),
                bias=True,
                stride=1,
                padding=(3, 2, 2, 3),
                dilation=1,
                groups=2,
            ),
        ]

        for idx, cfg in enumerate(cases):
            x = _rand_tensor(rng, cfg["x"], requires_grad=True)
            w = _rand_tensor(rng, cfg["w"], requires_grad=True)
            b = _rand_tensor(rng, (cfg["w"][0],), requires_grad=True) if cfg["bias"] else None

            y = engine.conv2d(
                x,
                w,
                bias=b,
                stride=cfg["stride"],
                padding=cfg["padding"],
                dilation=cfg["dilation"],
                groups=cfg["groups"],
            )
            g_out = [rng.uniform(-1.5, 1.5) for _ in range(y.numel())]
            y.backward(g_out)

            params = [x, w, b] if b is not None else [x, w]

            def fwd(ps: list[engine.Tensor], c: dict[str, Any] = cfg) -> engine.Tensor:
                return engine.conv2d(
                    ps[0],
                    ps[1],
                    bias=ps[2] if c["bias"] else None,
                    stride=c["stride"],
                    padding=c["padding"],
                    dilation=c["dilation"],
                    groups=c["groups"],
                )

            num_grads = _central_finite_diff(fwd, params, g_out, eps=1e-6)
            assert x.grad is not None and w.grad is not None
            self.assertListClose(x.grad, num_grads[0], tol=1e-7, msg=f"case {idx} grad_x")
            self.assertListClose(w.grad, num_grads[1], tol=1e-7, msg=f"case {idx} grad_w")
            if b is not None:
                assert b.grad is not None
                self.assertListClose(b.grad, num_grads[2], tol=1e-7, msg=f"case {idx} grad_b")


class TestConv2dBoundariesAndEdgeCases(unittest.TestCase):
    def assertIsPositiveZero(self, value: float) -> None:
        self.assertEqual(value, 0.0)
        self.assertGreater(math.copysign(1.0, value), 0.0)

    def test_06_strided_remainder_and_gap_pixels_exact_zero_grad(self) -> None:
        # H_in=6, W_in=6, K=2x2, stride=3 -> oh=0 sees {0,1}, oh=1 sees {3,4}; rows/cols 2 and 5 NEVER visited!
        x = engine.Tensor([float(i + 1) for i in range(36)], shape=(1, 1, 6, 6), requires_grad=True)
        w = engine.Tensor([2.0, -3.0, 4.0, 5.0], shape=(1, 1, 2, 2), requires_grad=True)
        y = engine.conv2d(x, w, stride=3, padding=0, dilation=1, groups=1)
        self.assertEqual(y.shape, (1, 1, 2, 2))
        y.backward([1.0, 2.0, 3.0, 4.0])
        xg = x.grad_nested()[0][0]
        for ih in range(6):
            for iw in range(6):
                if ih in (2, 5) or iw in (2, 5):
                    self.assertIsPositiveZero(xg[ih][iw])
                else:
                    self.assertNotEqual(xg[ih][iw], 0.0)

    def test_07_dilated_holes_exact_zero_and_overlap_accumulation(self) -> None:
        # H_in=5, W_in=5, K=2x2, stride=2, dilation=2 -> eff_k=3, H_out=2, W_out=2
        # oh=0 -> ih in {0, 2}; oh=1 -> ih in {2, 4}. Rows/cols 1 and 3 are dilated holes!
        # Pixel (2, 2) is hit by ALL 4 output windows:
        #   (oh=0,ow=0,kh=1,kw=1), (oh=0,ow=1,kh=1,kw=0), (oh=1,ow=0,kh=0,kw=1), (oh=1,ow=1,kh=0,kw=0).
        x = engine.Tensor([1.0] * 25, shape=(1, 1, 5, 5), requires_grad=True)
        w = engine.Tensor([1.0, 2.0, 3.0, 4.0], shape=(1, 1, 2, 2), requires_grad=True)
        y = engine.conv2d(x, w, stride=2, padding=0, dilation=2, groups=1)
        self.assertEqual(y.shape, (1, 1, 2, 2))
        g_out = [10.0, 20.0, 30.0, 40.0]
        y.backward(g_out)
        xg = x.grad_nested()[0][0]
        for ih in range(5):
            for iw in range(5):
                if ih in (1, 3) or iw in (1, 3):
                    self.assertIsPositiveZero(xg[ih][iw])
        expected_center = 10.0 * 4.0 + 20.0 * 3.0 + 30.0 * 2.0 + 40.0 * 1.0
        self.assertEqual(xg[2][2], expected_center)

    def test_08_pure_padding_outputs_and_missed_input_pixel(self) -> None:
        # Case A: 1x1 input, 1x1 kernel, padding=(2, 1, 1, 2) -> 4x4 output, only (2, 1) touches x
        x = engine.Tensor([7.0], shape=(1, 1, 1, 1), requires_grad=True)
        w = engine.Tensor([3.0], shape=(1, 1, 1, 1), requires_grad=True)
        b = engine.Tensor([1.5], shape=(1,), requires_grad=True)
        y = engine.conv2d(x, w, b, padding=(2, 1, 1, 2))
        self.assertEqual(y.shape, (1, 1, 4, 4))
        yn = y.to_nested()[0][0]
        for oh in range(4):
            for ow in range(4):
                expected = 1.5 + 21.0 if (oh == 2 and ow == 1) else 1.5
                self.assertEqual(yn[oh][ow], expected)
        g_out = [float(i + 1) for i in range(16)]
        y.backward(g_out)
        # Index of (oh=2, ow=1) in 4x4 is 2*4+1 = 9 -> g_out[9] = 10.0
        self.assertEqual(x.grad, [30.0])
        self.assertEqual(w.grad, [70.0])
        self.assertEqual(b.grad, [sum(g_out)])

        # Case B: dilated kernel completely skips the single input pixel
        # H_in=1, K_h=3, d_h=2, pad_top=3, pad_bottom=1 -> padded_h=5, eff_kh=5, H_out=1
        # ih = -3, -1, +1 -> NONE in [0, 1)
        x2 = engine.Tensor([9.0], shape=(1, 1, 1, 1), requires_grad=True)
        w2 = engine.Tensor([2.0, 3.0, 4.0], shape=(1, 1, 3, 1), requires_grad=True)
        b2 = engine.Tensor([5.0], shape=(1,), requires_grad=True)
        y2 = engine.conv2d(x2, w2, b2, padding=(3, 1, 0, 0), dilation=(2, 1))
        self.assertEqual(y2.shape, (1, 1, 1, 1))
        self.assertEqual(y2.data, [5.0])
        y2.backward([6.0])
        self.assertEqual(x2.grad, [0.0])
        self.assertEqual(w2.grad, [0.0, 0.0, 0.0])
        self.assertEqual(b2.grad, [6.0])

    def test_09_no_negative_index_wraparound_and_clean_positive_zero(self) -> None:
        # Large sentinel values on right/bottom border must NEVER leak into top/left zero-padding
        x = engine.Tensor([1.0, 1000.0, 1000.0, 1000.0], shape=(1, 1, 2, 2), requires_grad=True)
        w = engine.Tensor([1.0, 1.0, 1.0, 1.0], shape=(1, 1, 2, 2), requires_grad=True)
        y = engine.conv2d(x, w, padding=(1, 0, 1, 0))
        # At (oh=0, ow=0), window covers ih in {-1, 0}, iw in {-1, 0} -> only (0, 0)=1.0 is in bounds!
        self.assertEqual(y.to_nested()[0][0][0][0], 1.0)

        # Negative zero normalization in forward and backward
        x0 = engine.Tensor([-1.0], shape=(1, 1, 1, 1), requires_grad=True)
        w0 = engine.Tensor([0.0], shape=(1, 1, 1, 1), requires_grad=True)
        y0 = engine.conv2d(x0, w0)
        self.assertIsPositiveZero(y0.data[0])
        y0.backward([-0.0])
        assert x0.grad is not None and w0.grad is not None
        self.assertIsPositiveZero(x0.grad[0])
        self.assertIsPositiveZero(w0.grad[0])


class TestConv2dAutogradDAGAndRequiresGrad(unittest.TestCase):
    def assertListClose(
        self, actual: list[float], expected: list[float], tol: float = 1e-6, msg: str = ""
    ) -> None:
        self.assertEqual(len(actual), len(expected), msg=msg)
        for idx, (a, e) in enumerate(zip(actual, expected)):
            self.assertLessEqual(
                abs(a - e),
                tol,
                msg=f"{msg} mismatch at index {idx}: actual={a!r}, expected={e!r}, diff={abs(a - e)!r}",
            )

    def test_10_all_requires_grad_combinations(self) -> None:
        for use_bias in (False, True):
            for x_req in (False, True):
                for w_req in (False, True):
                    b_reqs = (False, True) if use_bias else (False,)
                    for b_req in b_reqs:
                        x = engine.Tensor([1.0, 2.0, 3.0, 4.0], shape=(1, 2, 1, 2), requires_grad=x_req)
                        w = engine.Tensor([0.5, -1.5], shape=(2, 1, 1, 1), requires_grad=w_req)
                        b = engine.Tensor([0.25, -0.75], shape=(2,), requires_grad=b_req) if use_bias else None
                        y = engine.conv2d(x, w, b, groups=2)
                        expected_req = x_req or w_req or (use_bias and b_req)
                        self.assertEqual(y.requires_grad, expected_req)
                        if not expected_req:
                            with self.assertRaises(ValueError):
                                y.backward([1.0, 1.0, 1.0, 1.0])
                            self.assertIsNone(x.grad)
                            self.assertIsNone(w.grad)
                            if b is not None:
                                self.assertIsNone(b.grad)
                        else:
                            y.backward([1.0, 2.0, 3.0, 4.0])
                            if x_req:
                                self.assertEqual(x.grad, [0.5, 1.0, -4.5, -6.0])
                            else:
                                self.assertIsNone(x.grad)
                            if w_req:
                                self.assertEqual(w.grad, [1.0 * 1.0 + 2.0 * 2.0, 3.0 * 3.0 + 4.0 * 4.0])
                            else:
                                self.assertIsNone(w.grad)
                            if b is not None:
                                if b_req:
                                    self.assertEqual(b.grad, [3.0, 7.0])
                                else:
                                    self.assertIsNone(b.grad)

    def test_11_backprop_through_frozen_intermediate_layer(self) -> None:
        rng = random.Random(303)
        x = _rand_tensor(rng, (1, 4, 4, 4), requires_grad=True)
        w1 = _rand_tensor(rng, (4, 2, 2, 2), requires_grad=True)
        b1 = _rand_tensor(rng, (4,), requires_grad=True)
        # Frozen intermediate layer
        w2 = _rand_tensor(rng, (4, 1, 2, 2), requires_grad=False)
        b2 = _rand_tensor(rng, (4,), requires_grad=False)
        # Trainable final layer
        w3 = _rand_tensor(rng, (2, 2, 1, 1), requires_grad=True)
        b3 = _rand_tensor(rng, (2,), requires_grad=True)

        def fwd(ps: list[engine.Tensor]) -> engine.Tensor:
            h1 = engine.conv2d(ps[0], ps[1], ps[2], padding=1, groups=2)
            h2 = engine.conv2d(h1, w2, b2, stride=1, padding=0, groups=4)
            return engine.conv2d(h2, ps[3], ps[4], stride=2, groups=2)

        y = fwd([x, w1, b1, w3, b3])
        g_out = [rng.uniform(-1.0, 1.0) for _ in range(y.numel())]
        y.backward(g_out)

        # Frozen layer must NOT have gradients allocated
        self.assertIsNone(w2.grad)
        self.assertIsNone(b2.grad)

        # Trainable upstream and downstream tensors must match finite differences
        num_grads = _central_finite_diff(fwd, [x, w1, b1, w3, b3], g_out, eps=1e-6)
        for name, param, ng in zip(("x", "w1", "b1", "w3", "b3"), (x, w1, b1, w3, b3), num_grads):
            assert param.grad is not None
            self.assertListClose(param.grad, ng, tol=1e-7, msg=f"frozen-middle {name}")

    def test_12_dag_residual_stacked_relu_shared_weight_and_self_conv(self) -> None:
        rng = random.Random(404)

        # (a) Residual skip + stacked conv -> relu -> conv
        # Shift inputs away from 0 to stay off ReLU kink during finite-diff
        x = _rand_tensor(rng, (1, 4, 4, 4), low=0.4, high=1.2)
        w1 = _rand_tensor(rng, (4, 2, 3, 3), low=-0.4, high=0.8)
        b1 = _rand_tensor(rng, (4,), low=0.2, high=0.6)
        w2 = _rand_tensor(rng, (4, 1, 1, 1), low=-0.5, high=0.7)
        b2 = _rand_tensor(rng, (4,), low=-0.2, high=0.3)

        def fwd_res(ps: list[engine.Tensor]) -> engine.Tensor:
            h = engine.conv2d(ps[0], ps[1], ps[2], padding=1, groups=2)
            # Ensure h has no element near 0 (avoid kink)
            act = h.relu()
            out = engine.conv2d(act, ps[3], ps[4], groups=4) + ps[0]
            return out

        y_res = fwd_res([x, w1, b1, w2, b2])
        g_res = [rng.uniform(-1.0, 1.0) for _ in range(y_res.numel())]
        y_res.backward(g_res)
        ng_res = _central_finite_diff(fwd_res, [x, w1, b1, w2, b2], g_res, eps=1e-6)
        for name, p, ng in zip(("x", "w1", "b1", "w2", "b2"), (x, w1, b1, w2, b2), ng_res):
            assert p.grad is not None
            self.assertListClose(p.grad, ng, tol=1e-6, msg=f"residual {name}")

        # (b) Shared weights across two branches
        x1 = _rand_tensor(rng, (1, 4, 3, 3))
        x2 = _rand_tensor(rng, (1, 4, 3, 3))
        ws = _rand_tensor(rng, (4, 2, 2, 2))
        bs = _rand_tensor(rng, (4,))

        def fwd_shared(ps: list[engine.Tensor]) -> engine.Tensor:
            return engine.conv2d(ps[0], ps[2], ps[3], groups=2) + engine.conv2d(ps[1], ps[2], ps[3], groups=2)

        y_sh = fwd_shared([x1, x2, ws, bs])
        g_sh = [rng.uniform(-1.0, 1.0) for _ in range(y_sh.numel())]
        y_sh.backward(g_sh)
        ng_sh = _central_finite_diff(fwd_shared, [x1, x2, ws, bs], g_sh, eps=1e-6)
        for name, p, ng in zip(("x1", "x2", "ws", "bs"), (x1, x2, ws, bs), ng_sh):
            assert p.grad is not None
            self.assertListClose(p.grad, ng, tol=1e-7, msg=f"shared {name}")

        # (c) Same Tensor passed as both x and weight (shape (2, 2, 2, 2), groups=1)
        t = _rand_tensor(rng, (2, 2, 2, 2))

        def fwd_self(ps: list[engine.Tensor]) -> engine.Tensor:
            return engine.conv2d(ps[0], ps[0], padding=1, groups=1)

        y_self = fwd_self([t])
        g_self = [rng.uniform(-1.0, 1.0) for _ in range(y_self.numel())]
        y_self.backward(g_self)
        ng_self = _central_finite_diff(fwd_self, [t], g_self, eps=1e-6)
        assert t.grad is not None
        self.assertListClose(t.grad, ng_self[0], tol=1e-7, msg="self-conv t.grad")

        # (d) Repeated backward accumulation & zero_grad
        first_grad = list(t.grad)
        y_self.backward(g_self)
        self.assertListClose(t.grad, [2.0 * v for v in first_grad], tol=1e-12, msg="repeated backward")
        t.zero_grad()
        self.assertIsNone(t.grad)
        y_self.backward(g_self)
        assert t.grad is not None
        self.assertListClose(t.grad, first_grad, tol=1e-12, msg="after zero_grad")

    def test_13_external_mutation_after_forward_does_not_corrupt_backward(self) -> None:
        x = engine.Tensor([4.0, 5.0], shape=(1, 2, 1, 1), requires_grad=True)
        w = engine.Tensor([2.0, 3.0], shape=(2, 1, 1, 1), requires_grad=True)
        y = engine.conv2d(x, w, groups=2)
        # Mutate underlying data lists after forward
        x.data[:] = [99.0, -99.0]
        w.data[:] = [77.0, -77.0]
        y.backward([1.0, 1.0])
        self.assertEqual(x.grad, [2.0, 3.0])
        self.assertEqual(w.grad, [4.0, 5.0])


class TestConv2dStrictValidationAndRunner(unittest.TestCase):
    def _valid_tensors(self) -> tuple[engine.Tensor, engine.Tensor, engine.Tensor]:
        x = engine.Tensor([1.0] * 18, shape=(1, 2, 3, 3), requires_grad=True)
        w = engine.Tensor([1.0] * 16, shape=(4, 1, 2, 2), requires_grad=True)
        b = engine.Tensor([0.5] * 4, shape=(4,), requires_grad=True)
        return x, w, b

    def test_14_validation_types_ranks_and_zero_dims(self) -> None:
        x, w, b = self._valid_tensors()

        # Non-Tensor inputs
        for bad in ([[[[1.0]]]], 1.0, "x", None):
            with self.assertRaises(ValueError):
                engine.conv2d(bad, w)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                engine.conv2d(x, bad)  # type: ignore[arg-type]
        for bad_bias in ([0.1, 0.2, 0.3, 0.4], 0.5, "b"):
            with self.assertRaises(ValueError):
                engine.conv2d(x, w, bias=bad_bias, groups=2)  # type: ignore[arg-type]

        # Invalid ranks
        for bad_shape in ((), (4,), (2, 2), (1, 2, 2), (1, 1, 2, 2, 1)):
            bad_t = engine.Tensor([1.0] * engine.numel(bad_shape), shape=bad_shape)
            with self.assertRaises(ValueError):
                engine.conv2d(bad_t, w, groups=2)
            with self.assertRaises(ValueError):
                engine.conv2d(x, bad_t, groups=2)
        for bad_b_shape in ((), (4, 1), (1, 4), (1, 4, 1, 1)):
            bad_b = engine.Tensor([1.0] * engine.numel(bad_b_shape), shape=bad_b_shape)
            with self.assertRaises(ValueError):
                engine.conv2d(x, w, bias=bad_b, groups=2)

        # Zero dimensions in x and weight
        for zero_x_shape in ((0, 2, 3, 3), (1, 0, 3, 3), (1, 2, 0, 3), (1, 2, 3, 0)):
            zx = engine.Tensor([], shape=zero_x_shape)
            with self.assertRaises(ValueError):
                engine.conv2d(zx, w, groups=2)
        for zero_w_shape in ((0, 1, 2, 2), (4, 0, 2, 2), (4, 1, 0, 2), (4, 1, 2, 0)):
            zw = engine.Tensor([], shape=zero_w_shape)
            with self.assertRaises(ValueError):
                engine.conv2d(x, zw, groups=2)

    def test_15_validation_groups_stride_dilation_padding_channels_and_output_size(self) -> None:
        x, w, b = self._valid_tensors()

        # Invalid groups (bool, non-int, < 1)
        for bad_g in (0, -1, -2, True, False, 1.0, 2.0, "2", None, [2]):
            with self.assertRaises(ValueError, msg=f"groups={bad_g!r}"):
                engine.conv2d(x, w, groups=bad_g)  # type: ignore[arg-type]

        # Invalid stride & dilation (bool, non-int, < 1, bad arity, str/bytes)
        bad_pairs: list[Any] = [
            0,
            -1,
            True,
            False,
            1.0,
            None,
            "11",
            b"\x01\x01",
            [],
            (1,),
            (1, 1, 1),
            (0, 1),
            (1, 0),
            (-1, 2),
            (True, 1),
            (1, False),
            (1.0, 1),
            [1, None],
        ]
        for bad in bad_pairs:
            with self.assertRaises(ValueError, msg=f"stride={bad!r}"):
                engine.conv2d(x, w, stride=bad, groups=2)  # type: ignore[arg-type]
            with self.assertRaises(ValueError, msg=f"dilation={bad!r}"):
                engine.conv2d(x, w, dilation=bad, groups=2)  # type: ignore[arg-type]

        # Invalid padding (bool, non-int, < 0, bad arity, str/bytes)
        bad_pads: list[Any] = [
            -1,
            True,
            False,
            0.0,
            1.0,
            None,
            "same",
            "00",
            b"\x00\x00",
            [],
            (0,),
            (0, 0, 0),
            (0, 0, 0, 0, 0),
            (-1, 0),
            (0, -1),
            (0, 0, -1, 0),
            (0, 0, 0, -1),
            (True, 0),
            (0, False),
            (0, 0, True, 0),
            (0, 0, 0, 0.0),
        ]
        for bad in bad_pads:
            with self.assertRaises(ValueError, msg=f"padding={bad!r}"):
                engine.conv2d(x, w, padding=bad, groups=2)  # type: ignore[arg-type]

        # Channel / group divisibility & weight/bias mismatch
        # C_in % groups != 0 (C_in=3, groups=2)
        x3 = engine.Tensor([1.0] * 27, shape=(1, 3, 3, 3))
        with self.assertRaises(ValueError):
            engine.conv2d(x3, w, groups=2)
        # C_out % groups != 0 (C_in=2, C_out=3, groups=2)
        w3 = engine.Tensor([1.0] * 12, shape=(3, 1, 2, 2))
        with self.assertRaises(ValueError):
            engine.conv2d(x, w3, groups=2)
        # weight.shape[1] != C_in // groups (C_in=2, groups=2 expects 1, weight has 2)
        w_bad_in = engine.Tensor([1.0] * 32, shape=(4, 2, 2, 2))
        with self.assertRaises(ValueError):
            engine.conv2d(x, w_bad_in, groups=2)
        # bias.shape[0] != C_out
        b_bad = engine.Tensor([0.0, 0.0], shape=(2,))
        with self.assertRaises(ValueError):
            engine.conv2d(x, w, bias=b_bad, groups=2)

        # Effective kernel exceeds padded input (H_out <= 0 or W_out <= 0)
        w_big = engine.Tensor([1.0] * 64, shape=(4, 1, 4, 4))
        with self.assertRaises(ValueError):
            engine.conv2d(x, w_big, padding=0, groups=2)
        # Dilated kernel exceeds input: H_in=3, K_h=2, dilation=3 -> eff_kh=4 > 3
        with self.assertRaises(ValueError):
            engine.conv2d(x, w, padding=0, dilation=(3, 1), groups=2)
        # Asymmetric padding still too small in W: W_in=3, pad_left=0, pad_right=0, K_w=2, d_w=3 -> eff_kw=4 > 3
        with self.assertRaises(ValueError):
            engine.conv2d(x, w, padding=(1, 1, 0, 0), dilation=(3, 3), groups=2)

    def test_16_json_runner_multistep_validation_and_determinism(self) -> None:
        # Structured error from run()
        bad_payload = {
            "tensors": {
                "x": {"shape": [1, 3, 2, 2], "data": [1.0] * 12, "requires_grad": True},
                "w": {"shape": [4, 1, 1, 1], "data": [1.0] * 4, "requires_grad": True},
            },
            "ops": [{"op": "conv2d", "out": "y", "x": "x", "weight": "w", "groups": 2}],
        }
        err_res = engine.run(bad_payload)
        self.assertEqual(err_res["status"], "error")
        self.assertEqual(err_res["error_type"], "ValueError")
        self.assertTrue(len(err_res["error"]) > 0)

        # Bool in JSON padding -> structured ValueError
        bad_bool_payload = {
            "tensors": {
                "x": {"shape": [1, 2, 2, 2], "data": [1.0] * 8},
                "w": {"shape": [2, 1, 1, 1], "data": [1.0, 2.0]},
            },
            "ops": [{"op": "conv2d", "out": "y", "x": "x", "weight": "w", "groups": 2, "padding": True}],
        }
        err_bool = engine.run(bad_bool_payload)
        self.assertEqual(err_bool["status"], "error")
        self.assertEqual(err_bool["error_type"], "ValueError")

        # Multi-op + multi-step backward with zero_grad reset + determinism
        payload = {
            "tensors": {
                "x": {"shape": [1, 4, 3, 3], "data": [0.1 * (i - 10) for i in range(36)], "requires_grad": True},
                "w1": {"shape": [4, 2, 2, 2], "data": [0.2 * ((i % 5) - 2) for i in range(32)], "requires_grad": True},
                "b1": {"shape": [4], "data": [0.5, -0.25, 0.75, 0.1], "requires_grad": True},
                "w2": {"shape": [2, 1, 2, 2], "data": [0.3 * (i - 3) for i in range(8)], "requires_grad": False},
            },
            "ops": [
                {
                    "op": "conv2d",
                    "out": "h1",
                    "x": "x",
                    "weight": "w1",
                    "bias": "b1",
                    "stride": [1, 1],
                    "padding": [1, 0, 0, 1],
                    "dilation": [1, 1],
                    "groups": 2,
                },
                {"op": "relu", "out": "a1", "x": "h1"},
                {"op": "add", "out": "res", "a": "a1", "b": "x"},
                {
                    "op": "conv2d",
                    "out": "h2",
                    "x": "res",
                    "weight": "w2",
                    "stride": 2,
                    "padding": 0,
                    "dilation": 1,
                    "groups": 2,
                },
                {"op": "sum", "out": "loss", "x": "h2"},
            ],
            "outputs": ["h1", "h2", "loss"],
            "backward": [
                {"target": "loss"},
                {"target": "loss"},
                {"target": "loss", "zero_grad": True},
            ],
            "grad_names": ["x", "w1", "b1", "w2"],
        }
        # Note: res has C_in=4, w2 has (C_out=2, C_in//groups=1) -> fails validation because 4//2=2 != 1!
        # Let's verify that catches it, then fix w2 shape to (2, 2, 2, 2) and run!
        bad_shape_res = engine.run(payload)
        self.assertEqual(bad_shape_res["status"], "error")
        self.assertEqual(bad_shape_res["error_type"], "ValueError")

        payload["tensors"]["w2"] = {
            "shape": [2, 2, 2, 2],
            "data": [0.3 * (i - 7) for i in range(16)],
            "requires_grad": False,
        }
        r1 = engine.run(payload)
        r2 = engine.run(payload)
        self.assertEqual(r1["status"], "ok")
        self.assertEqual(r1, r2)  # 100% deterministic
        self.assertIsNone(r1["grads"]["w2"])
        self.assertIsNotNone(r1["grads"]["x"])
        self.assertIsNotNone(r1["grads"]["w1"])
        self.assertIsNotNone(r1["grads"]["b1"])

    def test_17_zero_upstream_grad_and_scalar_backward(self) -> None:
        # All-zero upstream gradient must allocate exact 0.0 grads for requires_grad=True tensors
        x = engine.Tensor([1.5, -2.5], shape=(1, 2, 1, 1), requires_grad=True)
        w = engine.Tensor([3.0, -4.0], shape=(2, 1, 1, 1), requires_grad=True)
        b = engine.Tensor([0.5, -0.5], shape=(2,), requires_grad=True)
        y = engine.conv2d(x, w, b, groups=2)
        y.backward([0.0, 0.0])
        self.assertEqual(x.grad, [0.0, 0.0])
        self.assertEqual(w.grad, [0.0, 0.0])
        self.assertEqual(b.grad, [0.0, 0.0])

        # Scalar 1x1x1x1 conv2d output allows implicit backward() with grad_output=None
        xs = engine.Tensor([2.0, 3.0, 4.0, 5.0], shape=(1, 1, 2, 2), requires_grad=True)
        ws = engine.Tensor([1.0, -1.0, 2.0, -2.0], shape=(1, 1, 2, 2), requires_grad=True)
        bs = engine.Tensor([0.25], shape=(1,), requires_grad=True)
        ys = engine.conv2d(xs, ws, bs)
        self.assertEqual(ys.shape, (1, 1, 1, 1))
        ys.backward()
        self.assertEqual(xs.grad, [1.0, -1.0, 2.0, -2.0])
        self.assertEqual(ws.grad, [2.0, 3.0, 4.0, 5.0])
        self.assertEqual(bs.grad, [1.0])

    def test_18_randomized_fuzz_vs_naive_and_finite_diff(self) -> None:
        rng = random.Random(2259601)
        for trial in range(20):
            groups = rng.choice([1, 2, 3, 4])
            c_in_g = rng.choice([1, 2])
            c_out_g = rng.choice([1, 2])
            n_b = rng.choice([1, 2])
            h_in = rng.randint(2, 5)
            w_in = rng.randint(2, 5)
            k_h = rng.randint(1, 3)
            k_w = rng.randint(1, 3)
            s_h = rng.randint(1, 3)
            s_w = rng.randint(1, 3)
            d_h = rng.randint(1, 2)
            d_w = rng.randint(1, 2)
            p_top = rng.randint(0, 2)
            p_bot = rng.randint(0, 2)
            p_left = rng.randint(0, 2)
            p_right = rng.randint(0, 2)
            # Ensure padded input >= effective kernel
            eff_kh = d_h * (k_h - 1) + 1
            eff_kw = d_w * (k_w - 1) + 1
            if h_in + p_top + p_bot < eff_kh:
                p_top += eff_kh - (h_in + p_top + p_bot)
            if w_in + p_left + p_right < eff_kw:
                p_right += eff_kw - (w_in + p_left + p_right)

            use_bias = rng.choice([True, False])
            x = _rand_tensor(rng, (n_b, groups * c_in_g, h_in, w_in), requires_grad=True)
            w = _rand_tensor(rng, (groups * c_out_g, c_in_g, k_h, k_w), requires_grad=True)
            b = _rand_tensor(rng, (groups * c_out_g,), requires_grad=True) if use_bias else None

            padding_arg: Any = (p_top, p_bot, p_left, p_right)
            if p_top == p_bot == p_left == p_right:
                padding_arg = p_top
            elif p_top == p_bot and p_left == p_right:
                padding_arg = (p_top, p_left)

            y = engine.conv2d(
                x, w, b, stride=(s_h, s_w), padding=padding_arg, dilation=(d_h, d_w), groups=groups
            )
            ref_shape, ref_data = _naive_conv2d_forward(
                x, w, b, (s_h, s_w), (p_top, p_bot, p_left, p_right), (d_h, d_w), groups
            )
            self.assertEqual(y.shape, ref_shape, msg=f"trial {trial} shape")
            for a, e in zip(y.data, ref_data):
                self.assertLessEqual(abs(a - e), 1e-12, msg=f"trial {trial} forward")

            g_out = [rng.uniform(-1.0, 1.0) for _ in range(y.numel())]
            y.backward(g_out)
            params = [x, w, b] if b is not None else [x, w]

            def fwd(
                ps: list[engine.Tensor],
                ub: bool = use_bias,
                st: tuple[int, int] = (s_h, s_w),
                pd: Any = padding_arg,
                dl: tuple[int, int] = (d_h, d_w),
                gr: int = groups,
            ) -> engine.Tensor:
                return engine.conv2d(
                    ps[0], ps[1], ps[2] if ub else None, stride=st, padding=pd, dilation=dl, groups=gr
                )

            num_grads = _central_finite_diff(fwd, params, g_out, eps=1e-6)
            for p_idx, (param, ng) in enumerate(zip(params, num_grads)):
                assert param.grad is not None
                for a, e in zip(param.grad, ng):
                    self.assertLessEqual(abs(a - e), 1e-7, msg=f"trial {trial} param {p_idx}")

    def test_19_end_to_end_mse_loss_and_gd_step(self) -> None:
        rng = random.Random(999)
        x = _rand_tensor(rng, (2, 4, 4, 4), requires_grad=True)
        w = _rand_tensor(rng, (4, 2, 3, 3), requires_grad=True)
        b = _rand_tensor(rng, (4,), requires_grad=True)
        target = _rand_tensor(rng, (2, 4, 2, 2), requires_grad=False)

        def mse(ps: list[engine.Tensor]) -> engine.Tensor:
            pred = engine.conv2d(ps[0], ps[1], ps[2], stride=2, padding=(1, 0, 0, 1), groups=2)
            diff = pred - target
            return (diff * diff).sum()

        loss_before = mse([x, w, b])
        loss_before.backward()
        ng = _central_finite_diff(mse, [x, w, b], [1.0], eps=1e-6)
        for p, g_ref in zip((x, w, b), ng):
            assert p.grad is not None
            for a, e in zip(p.grad, g_ref):
                self.assertLessEqual(abs(a - e), 1e-6)

        # Single small gradient descent step strictly reduces MSE loss
        lr = 1e-3
        x2 = engine.Tensor([v - lr * g for v, g in zip(x.data, x.grad or [])], shape=x.shape)
        w2 = engine.Tensor([v - lr * g for v, g in zip(w.data, w.grad or [])], shape=w.shape)
        b2 = engine.Tensor([v - lr * g for v, g in zip(b.data, b.grad or [])], shape=b.shape)
        loss_after = mse([x2, w2, b2])
        self.assertLess(loss_after.data[0], loss_before.data[0])


if __name__ == "__main__":
    unittest.main()
