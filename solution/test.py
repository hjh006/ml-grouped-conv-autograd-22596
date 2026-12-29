#!/usr/bin/env python3
"""24 self-verification tests for Order #22596 (Bid #87402) Grouped Conv2D Autograd engine."""
from __future__ import annotations

import copy
import json
import math
import subprocess
import sys
import unittest
from pathlib import Path
from typing import Callable

import engine


def _finite_diff_check(
    fn: Callable[[], engine.Tensor],
    params: list[engine.Tensor],
    eps: float = 1e-6,
    tol: float = 1e-6,
) -> None:
    """Verify analytic gradients from fn().backward() against central finite differences."""
    for p in params:
        p.zero_grad()
    loss = fn()
    loss.backward()
    analytic = [None if p.grad is None else list(p.grad) for p in params]

    for p_idx, p in enumerate(params):
        if not p.requires_grad:
            assert analytic[p_idx] is None, f"Frozen param {p_idx} unexpectedly got grad"
            continue
        assert analytic[p_idx] is not None, f"Trainable param {p_idx} missing grad"
        grad_a = analytic[p_idx]
        assert grad_a is not None
        for i in range(len(p.data)):
            orig = p.data[i]
            p.data[i] = orig + eps
            l_plus = fn().data[0]
            p.data[i] = orig - eps
            l_minus = fn().data[0]
            p.data[i] = orig
            num_g = (l_plus - l_minus) / (2.0 * eps)
            diff = abs(grad_a[i] - num_g)
            scale = max(1.0, abs(num_g))
            assert diff <= tol * scale, (
                f"Gradcheck mismatch at param[{p_idx}][{i}]: analytic={grad_a[i]:.9f}, "
                f"numeric={num_g:.9f}, diff={diff:.3e}"
            )


def _seeded_values(count: int, seed: int = 1) -> list[float]:
    vals: list[float] = []
    state = seed * 1103515245 + 12345
    for _ in range(count):
        state = (state * 1103515245 + 12345) & 0x7FFFFFFF
        val = ((state % 2001) - 1000) / 500.0
        if abs(val) < 0.15:
            val = 0.25 if val >= 0.0 else -0.25
        vals.append(val)
    return vals


class TestGroupedConv2DReference(unittest.TestCase):
    def test_00_bid87402_canonical_2group_1x1_and_sample_json(self) -> None:
        # 2-channel input split into 2 groups, 1x1 kernels [2, 3], input [4, 5] -> [8, 15], grad [1, 1] -> [2, 3]
        x = engine.Tensor([4.0, 5.0], shape=(1, 2, 1, 1), requires_grad=True)
        w = engine.Tensor([2.0, 3.0], shape=(2, 1, 1, 1), requires_grad=True)
        y = engine.conv2d(x, w, bias=None, stride=1, padding=0, dilation=1, groups=2)
        self.assertEqual(y.shape, (1, 2, 1, 1))
        self.assertEqual(y.data, [8.0, 15.0])
        y.backward([1.0, 1.0])
        self.assertEqual(x.grad, [2.0, 3.0])
        self.assertEqual(w.grad, [4.0, 5.0])

        sample = Path(__file__).resolve().parent / "sample.json"
        if not sample.exists():
            sample = Path(__file__).resolve().parent.parent / "starter" / "sample.json"
        proc = subprocess.run(
            [sys.executable, str(Path(__file__).resolve().parent / "engine.py"), str(sample)],
            capture_output=True,
            text=True,
            check=True,
        )
        out = json.loads(proc.stdout)
        self.assertEqual(out["status"], "ok")
        self.assertEqual(out["outputs"]["y"]["data"], [8.0, 15.0])
        self.assertEqual(out["grads"]["x"]["data"], [2.0, 3.0])
        self.assertEqual(out["grads"]["w"]["data"], [4.0, 5.0])

    def test_01_standard_conv2d_exact_forward_and_gradcheck(self) -> None:
        x = engine.Tensor(_seeded_values(1 * 2 * 4 * 4, 11), shape=(1, 2, 4, 4), requires_grad=True)
        w = engine.Tensor(_seeded_values(3 * 2 * 3 * 3, 12), shape=(3, 2, 3, 3), requires_grad=True)
        b = engine.Tensor([0.2, -0.5, 1.1], shape=(3,), requires_grad=True)
        g_w = engine.Tensor(_seeded_values(1 * 3 * 2 * 2, 13), shape=(1, 3, 2, 2))

        def fn() -> engine.Tensor:
            return (engine.conv2d(x, w, b) * g_w).sum()

        out = engine.conv2d(x, w, b)
        self.assertEqual(out.shape, (1, 3, 2, 2))
        _finite_diff_check(fn, [x, w, b])

    def test_02_conv2d_without_bias(self) -> None:
        x = engine.Tensor(_seeded_values(2 * 2 * 3 * 4, 21), shape=(2, 2, 3, 4), requires_grad=True)
        w = engine.Tensor(_seeded_values(2 * 2 * 2 * 2, 22), shape=(2, 2, 2, 2), requires_grad=True)
        g_w = engine.Tensor(_seeded_values(2 * 2 * 2 * 3, 23), shape=(2, 2, 2, 3))
        _finite_diff_check(lambda: (engine.conv2d(x, w, None) * g_w).sum(), [x, w])

    def test_03_asymmetric_4tuple_padding_top_vs_bottom(self) -> None:
        x = engine.Tensor(_seeded_values(1 * 2 * 3 * 3, 31), shape=(1, 2, 3, 3), requires_grad=True)
        w = engine.Tensor(_seeded_values(2 * 2 * 3 * 3, 32), shape=(2, 2, 3, 3), requires_grad=True)
        y_top = engine.conv2d(x, w, padding=(2, 0, 1, 0))
        y_bot = engine.conv2d(x, w, padding=(0, 2, 0, 1))
        self.assertEqual(y_top.shape, (1, 2, 3, 2))
        self.assertEqual(y_bot.shape, (1, 2, 3, 2))
        self.assertNotEqual(y_top.data, y_bot.data)

        g_w = engine.Tensor(_seeded_values(y_top.numel(), 33), shape=y_top.shape)
        _finite_diff_check(lambda: (engine.conv2d(x, w, padding=(2, 0, 1, 0)) * g_w).sum(), [x, w])
        _finite_diff_check(lambda: (engine.conv2d(x, w, padding=(0, 2, 0, 1)) * g_w).sum(), [x, w])

    def test_04_asymmetric_2tuple_padding(self) -> None:
        x = engine.Tensor(_seeded_values(1 * 1 * 3 * 4, 41), shape=(1, 1, 3, 4), requires_grad=True)
        w = engine.Tensor(_seeded_values(2 * 1 * 3 * 2, 42), shape=(2, 1, 3, 2), requires_grad=True)
        y = engine.conv2d(x, w, padding=(2, 1))
        self.assertEqual(y.shape, (1, 2, 5, 5))
        g_w = engine.Tensor(_seeded_values(y.numel(), 43), shape=y.shape)
        _finite_diff_check(lambda: (engine.conv2d(x, w, padding=(2, 1)) * g_w).sum(), [x, w])

    def test_05_independent_stride_hw(self) -> None:
        x = engine.Tensor(_seeded_values(1 * 2 * 5 * 6, 51), shape=(1, 2, 5, 6), requires_grad=True)
        w = engine.Tensor(_seeded_values(2 * 2 * 2 * 3, 52), shape=(2, 2, 2, 3), requires_grad=True)
        y = engine.conv2d(x, w, stride=(2, 3), padding=(1, 0, 0, 2))
        self.assertEqual(y.shape, (1, 2, 3, 2))
        g_w = engine.Tensor(_seeded_values(y.numel(), 53), shape=y.shape)
        _finite_diff_check(
            lambda: (engine.conv2d(x, w, stride=(2, 3), padding=(1, 0, 0, 2)) * g_w).sum(),
            [x, w],
        )

    def test_06_independent_dilation_hw(self) -> None:
        x = engine.Tensor(_seeded_values(1 * 2 * 6 * 6, 61), shape=(1, 2, 6, 6), requires_grad=True)
        w = engine.Tensor(_seeded_values(2 * 2 * 2 * 3, 62), shape=(2, 2, 2, 3), requires_grad=True)
        y = engine.conv2d(x, w, dilation=(2, 1), padding=(1, 1, 0, 2))
        # H_out = (6+2 - 2*(2-1) - 1)//1 + 1 = 6; W_out = (6+2 - 1*(3-1) - 1)//1 + 1 = 6
        self.assertEqual(y.shape, (1, 2, 6, 6))
        g_w = engine.Tensor(_seeded_values(y.numel(), 63), shape=y.shape)
        _finite_diff_check(
            lambda: (engine.conv2d(x, w, dilation=(2, 1), padding=(1, 1, 0, 2)) * g_w).sum(),
            [x, w],
        )

    def test_07_depthwise_conv_groups_eq_cin(self) -> None:
        x = engine.Tensor(_seeded_values(2 * 3 * 4 * 5, 71), shape=(2, 3, 4, 5), requires_grad=True)
        w = engine.Tensor(_seeded_values(3 * 1 * 3 * 2, 72), shape=(3, 1, 3, 2), requires_grad=True)
        b = engine.Tensor([0.1, -0.2, 0.3], shape=(3,), requires_grad=True)
        y = engine.conv2d(x, w, b, stride=(1, 2), padding=(1, 0, 1, 1), groups=3)
        g_w = engine.Tensor(_seeded_values(y.numel(), 73), shape=y.shape)
        _finite_diff_check(
            lambda: (engine.conv2d(x, w, b, stride=(1, 2), padding=(1, 0, 1, 1), groups=3) * g_w).sum(),
            [x, w, b],
        )

    def test_08_grouped_conv_g2_full_combo(self) -> None:
        x = engine.Tensor(_seeded_values(2 * 4 * 5 * 5, 81), shape=(2, 4, 5, 5), requires_grad=True)
        w = engine.Tensor(_seeded_values(6 * 2 * 2 * 3, 82), shape=(6, 2, 2, 3), requires_grad=True)
        b = engine.Tensor(_seeded_values(6, 83), shape=(6,), requires_grad=True)
        y = engine.conv2d(x, w, b, stride=(2, 1), padding=(1, 2, 0, 1), dilation=(2, 1), groups=2)
        g_w = engine.Tensor(_seeded_values(y.numel(), 84), shape=y.shape)
        _finite_diff_check(
            lambda: (
                engine.conv2d(x, w, b, stride=(2, 1), padding=(1, 2, 0, 1), dilation=(2, 1), groups=2) * g_w
            ).sum(),
            [x, w, b],
        )

    def test_09_odd_input_remainder_pixels_zero_grad(self) -> None:
        x = engine.Tensor(_seeded_values(1 * 2 * 5 * 5, 91), shape=(1, 2, 5, 5), requires_grad=True)
        w = engine.Tensor(_seeded_values(2 * 2 * 2 * 2, 92), shape=(2, 2, 2, 2), requires_grad=True)
        y = engine.conv2d(x, w, stride=(2, 2), padding=0)
        self.assertEqual(y.shape, (1, 2, 2, 2))
        y.backward(_seeded_values(y.numel(), 93))
        gx_nested = x.grad_nested()
        for c in range(2):
            for col in range(5):
                self.assertEqual(gx_nested[0][c][4][col], 0.0)
            for row in range(5):
                self.assertEqual(gx_nested[0][c][row][4], 0.0)

    def test_10_multilayer_conv_relu_conv_gradcheck(self) -> None:
        x = engine.Tensor(_seeded_values(1 * 4 * 4 * 4, 101), shape=(1, 4, 4, 4), requires_grad=True)
        w1 = engine.Tensor(_seeded_values(4 * 2 * 2 * 2, 102), shape=(4, 2, 2, 2), requires_grad=True)
        b1 = engine.Tensor([0.7, -0.6, 0.8, -0.5], shape=(4,), requires_grad=True)
        w2 = engine.Tensor(_seeded_values(2 * 4 * 2 * 2, 103), shape=(2, 4, 2, 2), requires_grad=True)
        b2 = engine.Tensor([0.1, -0.2], shape=(2,), requires_grad=True)

        def forward_loss() -> engine.Tensor:
            h1 = engine.conv2d(x, w1, b1, stride=1, padding=(1, 0, 0, 1), groups=2)
            a1 = h1.relu()
            h2 = engine.conv2d(a1, w2, b2, stride=(1, 2), dilation=(2, 1), groups=1)
            return h2.sum()

        # Ensure no pre-activation lands near 0 so ReLU is smooth for central finite diffs
        h1_check = engine.conv2d(x, w1, b1, stride=1, padding=(1, 0, 0, 1), groups=2)
        for v in h1_check.data:
            self.assertGreater(abs(v), 1e-3)
        _finite_diff_check(forward_loss, [x, w1, b1, w2, b2])

    def test_11_residual_skip_grad_accumulation(self) -> None:
        x = engine.Tensor(_seeded_values(1 * 2 * 3 * 3, 111), shape=(1, 2, 3, 3), requires_grad=True)
        w = engine.Tensor(_seeded_values(2 * 1 * 3 * 3, 112), shape=(2, 1, 3, 3), requires_grad=True)
        b = engine.Tensor([0.25, -0.75], shape=(2,), requires_grad=True)
        g_w = engine.Tensor(_seeded_values(1 * 2 * 3 * 3, 113), shape=(1, 2, 3, 3))

        def fn() -> engine.Tensor:
            return ((engine.conv2d(x, w, b, padding=1, groups=2) + x) * g_w).sum()

        _finite_diff_check(fn, [x, w, b])

    def test_12_shared_weights_two_branches(self) -> None:
        x1 = engine.Tensor(_seeded_values(1 * 2 * 4 * 4, 121), shape=(1, 2, 4, 4), requires_grad=True)
        x2 = engine.Tensor(_seeded_values(1 * 2 * 4 * 4, 122), shape=(1, 2, 4, 4), requires_grad=True)
        w = engine.Tensor(_seeded_values(4 * 1 * 2 * 2, 123), shape=(4, 1, 2, 2), requires_grad=True)
        b = engine.Tensor([0.1, 0.2, -0.3, 0.4], shape=(4,), requires_grad=True)
        g_w = engine.Tensor(_seeded_values(1 * 4 * 3 * 3, 124), shape=(1, 4, 3, 3))

        def fn() -> engine.Tensor:
            y = engine.conv2d(x1, w, b, groups=2) + engine.conv2d(x2, w, b, groups=2)
            return (y * g_w).sum()

        _finite_diff_check(fn, [x1, x2, w, b])

    def test_13_frozen_weight_backpropagates_to_input(self) -> None:
        x = engine.Tensor(_seeded_values(1 * 2 * 4 * 4, 131), shape=(1, 2, 4, 4), requires_grad=True)
        w = engine.Tensor(_seeded_values(2 * 2 * 3 * 3, 132), shape=(2, 2, 3, 3), requires_grad=False)
        b = engine.Tensor([0.5, -0.5], shape=(2,), requires_grad=False)
        g_w = engine.Tensor(_seeded_values(1 * 2 * 2 * 2, 133), shape=(1, 2, 2, 2))
        _finite_diff_check(lambda: (engine.conv2d(x, w, b) * g_w).sum(), [x, w, b])
        self.assertIsNone(w.grad)
        self.assertIsNone(b.grad)

    def test_14_frozen_input_backpropagates_to_weight_and_bias(self) -> None:
        x = engine.Tensor(_seeded_values(1 * 2 * 4 * 4, 141), shape=(1, 2, 4, 4), requires_grad=False)
        w = engine.Tensor(_seeded_values(2 * 2 * 3 * 3, 142), shape=(2, 2, 3, 3), requires_grad=True)
        b = engine.Tensor([0.5, -0.5], shape=(2,), requires_grad=True)
        g_w = engine.Tensor(_seeded_values(1 * 2 * 2 * 2, 143), shape=(1, 2, 2, 2))
        _finite_diff_check(lambda: (engine.conv2d(x, w, b) * g_w).sum(), [x, w, b])
        self.assertIsNone(x.grad)

    def test_15_only_bias_requires_grad(self) -> None:
        x = engine.Tensor(_seeded_values(2 * 2 * 3 * 3, 151), shape=(2, 2, 3, 3), requires_grad=False)
        w = engine.Tensor(_seeded_values(3 * 2 * 2 * 2, 152), shape=(3, 2, 2, 2), requires_grad=False)
        b = engine.Tensor([0.1, -0.2, 0.3], shape=(3,), requires_grad=True)
        y = engine.conv2d(x, w, b)
        y.sum().backward()
        self.assertIsNone(x.grad)
        self.assertIsNone(w.grad)
        # Each channel has N * H_out * W_out = 2 * 2 * 2 = 8 elements
        self.assertEqual(b.grad, [8.0, 8.0, 8.0])

    def test_16_validation_rank_checks(self) -> None:
        w = engine.Tensor([1.0] * 4, shape=(1, 1, 2, 2))
        with self.assertRaises(ValueError):
            engine.conv2d(engine.Tensor([1.0] * 9, shape=(1, 3, 3)), w)
        x = engine.Tensor([1.0] * 9, shape=(1, 1, 3, 3))
        with self.assertRaises(ValueError):
            engine.conv2d(x, engine.Tensor([1.0] * 4, shape=(2, 2)))
        with self.assertRaises(ValueError):
            engine.conv2d(x, w, bias=engine.Tensor([1.0], shape=(1, 1)))

    def test_17_validation_group_and_channel_checks(self) -> None:
        x = engine.Tensor([1.0] * (1 * 4 * 3 * 3), shape=(1, 4, 3, 3))
        w_bad_ci = engine.Tensor([1.0] * (4 * 4 * 2 * 2), shape=(4, 4, 2, 2))
        with self.assertRaises(ValueError):
            engine.conv2d(x, w_bad_ci, groups=2)
        w_bad_co = engine.Tensor([1.0] * (3 * 2 * 2 * 2), shape=(3, 2, 2, 2))
        with self.assertRaises(ValueError):
            engine.conv2d(x, w_bad_co, groups=2)
        x_bad_cin = engine.Tensor([1.0] * (1 * 3 * 3 * 3), shape=(1, 3, 3, 3))
        with self.assertRaises(ValueError):
            engine.conv2d(x_bad_cin, engine.Tensor([1.0] * (2 * 1 * 2 * 2), shape=(2, 1, 2, 2)), groups=2)

    def test_18_validation_bool_and_non_positive_params(self) -> None:
        x = engine.Tensor([1.0] * 16, shape=(1, 1, 4, 4))
        w = engine.Tensor([1.0] * 4, shape=(1, 1, 2, 2))
        for kwargs in (
            {"groups": 0},
            {"groups": True},
            {"stride": 0},
            {"stride": (1, True)},
            {"stride": (1, 1, 1)},
            {"dilation": 0},
            {"dilation": (False, 1)},
            {"padding": -1},
            {"padding": (0, -1, 0, 0)},
            {"padding": (1, 1, 1)},
            {"padding": True},
        ):
            with self.assertRaises(ValueError, msg=f"Should reject {kwargs}"):
                engine.conv2d(x, w, **kwargs)  # type: ignore[arg-type]

    def test_19_validation_effective_kernel_exceeds_padded_input(self) -> None:
        x = engine.Tensor([1.0] * 9, shape=(1, 1, 3, 3))
        w = engine.Tensor([1.0] * 9, shape=(1, 1, 3, 3))
        with self.assertRaises(ValueError):
            engine.conv2d(x, w, dilation=2, padding=0)
        with self.assertRaises(ValueError):
            engine.conv2d(engine.Tensor([], shape=(1, 1, 0, 3)), w)

    def test_20_validation_bias_length_mismatch(self) -> None:
        x = engine.Tensor([1.0] * 9, shape=(1, 1, 3, 3))
        w = engine.Tensor([1.0] * 8, shape=(2, 1, 2, 2))
        b = engine.Tensor([1.0, 2.0, 3.0], shape=(3,))
        with self.assertRaises(ValueError):
            engine.conv2d(x, w, bias=b)

    def test_21_padding_larger_than_kernel_pure_bias_corners(self) -> None:
        x = engine.Tensor([1.0, 2.0, 3.0, 4.0], shape=(1, 1, 2, 2), requires_grad=True)
        w = engine.Tensor([1.0, 1.0, 1.0, 1.0], shape=(1, 1, 2, 2), requires_grad=True)
        b = engine.Tensor([7.5], shape=(1,), requires_grad=True)
        y = engine.conv2d(x, w, b, padding=(2, 2, 2, 2))
        # Top-left output pixel sees only padded zeros -> equals bias 7.5
        self.assertTrue(math.isclose(y.to_nested()[0][0][0][0], 7.5, abs_tol=1e-12))

    def test_22_single_output_pixel_exact_fit_with_dilation(self) -> None:
        x = engine.Tensor(_seeded_values(1 * 2 * 3 * 3, 221), shape=(1, 2, 3, 3), requires_grad=True)
        w = engine.Tensor(_seeded_values(2 * 2 * 2 * 2, 222), shape=(2, 2, 2, 2), requires_grad=True)
        y = engine.conv2d(x, w, dilation=2, padding=0)
        self.assertEqual(y.shape, (1, 2, 1, 1))
        g_w = engine.Tensor([0.5, -1.5], shape=(1, 2, 1, 1))
        _finite_diff_check(lambda: (engine.conv2d(x, w, dilation=2, padding=0) * g_w).sum(), [x, w])

    def test_23_run_entrypoint_error_reporting(self) -> None:
        payload = {
            "tensors": {
                "x": {"shape": [1, 3, 4, 4], "data": [1.0] * 48, "requires_grad": True},
                "w": {"shape": [2, 1, 2, 2], "data": [1.0] * 8, "requires_grad": True},
            },
            "ops": [{"op": "conv2d", "out": "y", "x": "x", "weight": "w", "groups": 2}],
        }
        out = engine.run(payload)
        self.assertEqual(out["status"], "error")
        self.assertEqual(out["error_type"], "ValueError")

    def test_24_determinism_on_complex_payload(self) -> None:
        payload = {
            "tensors": {
                "x": {"shape": [1, 4, 4, 4], "data": _seeded_values(64, 241), "requires_grad": True},
                "w": {"shape": [4, 2, 2, 2], "data": _seeded_values(32, 242), "requires_grad": True},
                "b": {"shape": [4], "data": [0.1, -0.2, 0.3, -0.4], "requires_grad": True},
            },
            "ops": [
                {
                    "op": "conv2d",
                    "out": "y",
                    "x": "x",
                    "weight": "w",
                    "bias": "b",
                    "stride": [1, 2],
                    "padding": [1, 0, 2, 1],
                    "dilation": [2, 1],
                    "groups": 2,
                },
                {"op": "sum", "out": "loss", "x": "y"},
            ],
            "outputs": ["y", "loss"],
            "backward": {"target": "loss"},
            "grad_names": ["x", "w", "b"],
        }
        r1 = engine.run(copy.deepcopy(payload))
        r2 = engine.run(copy.deepcopy(payload))
        self.assertEqual(r1, r2)


if __name__ == "__main__":
    unittest.main()
