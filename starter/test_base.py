#!/usr/bin/env python3
"""Baseline smoke tests (8 cases) for Tensor and autograd primitives that both starter and solution must pass."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import engine


class TestBaselineAutograd(unittest.TestCase):
    def test_01_cli_baseline_graph_invocation(self) -> None:
        payload = {
            "tensors": {
                "x": {"shape": [2, 2], "data": [-1.5, 2.0, 3.0, -0.5], "requires_grad": True},
                "w": {"shape": [2, 2], "data": [0.5, -1.0, 2.0, 4.0], "requires_grad": True},
                "b": {"shape": [2, 2], "data": [1.0, 0.5, -1.0, 0.25], "requires_grad": True},
            },
            "ops": [
                {"op": "mul", "out": "prod", "a": "x", "b": "w"},
                {"op": "add", "out": "shifted", "a": "prod", "b": "b"},
                {"op": "relu", "out": "act", "x": "shifted"},
                {"op": "sum", "out": "loss", "x": "act"},
            ],
            "outputs": ["act", "loss"],
            "backward": {"target": "loss"},
            "grad_names": ["x", "w", "b"],
        }
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as fp:
            json.dump(payload, fp)
            tmp_path = Path(fp.name)
        try:
            proc = subprocess.run(
                [sys.executable, str(Path(__file__).resolve().parent / "engine.py"), str(tmp_path)],
                capture_output=True,
                text=True,
                check=True,
            )
        finally:
            tmp_path.unlink(missing_ok=True)
        out = json.loads(proc.stdout)
        self.assertEqual(out["status"], "ok")
        self.assertEqual(out["outputs"]["act"]["data"], [0.25, 0.0, 5.0, 0.0])
        self.assertEqual(out["outputs"]["loss"]["data"], [5.25])
        self.assertEqual(out["grads"]["x"]["data"], [0.5, 0.0, 2.0, 0.0])
        self.assertEqual(out["grads"]["w"]["data"], [-1.5, 0.0, 3.0, 0.0])
        self.assertEqual(out["grads"]["b"]["data"], [1.0, 0.0, 1.0, 0.0])

    def test_02_tensor_creation_and_nested_conversion(self) -> None:
        t = engine.Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], requires_grad=True)
        self.assertEqual(t.shape, (2, 3))
        self.assertEqual(t.ndim, 2)
        self.assertEqual(t.numel(), 6)
        self.assertEqual(t.data, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        self.assertEqual(t.to_nested(), [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        self.assertIsNone(t.grad)

    def test_03_add_and_mul_elementwise_autograd(self) -> None:
        a = engine.Tensor([2.0, -3.0, 4.0], shape=(3,), requires_grad=True)
        b = engine.Tensor([5.0, 6.0, -1.0], shape=(3,), requires_grad=True)
        c = (a * b + a).sum()
        c.backward()
        self.assertEqual(c.data, [2.0 * 5.0 - 3.0 * 6.0 - 4.0 + 2.0 - 3.0 + 4.0])
        self.assertEqual(a.grad, [6.0, 7.0, 0.0])
        self.assertEqual(b.grad, [2.0, -3.0, 4.0])

    def test_04_relu_forward_and_subgradient(self) -> None:
        x = engine.Tensor([-2.0, 0.0, 0.5, 3.0], shape=(2, 2), requires_grad=True)
        y = x.relu()
        self.assertEqual(y.data, [0.0, 0.0, 0.5, 3.0])
        y.backward([10.0, 20.0, 30.0, -4.0])
        self.assertEqual(x.grad, [0.0, 0.0, 30.0, -4.0])

    def test_05_reshape_with_inferred_dim_and_backward(self) -> None:
        x = engine.Tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], shape=(2, 3), requires_grad=True)
        r = x.reshape((3, -1))
        self.assertEqual(r.shape, (3, 2))
        loss = (r * 2.0).sum()
        loss.backward()
        self.assertEqual(x.grad, [2.0, 2.0, 2.0, 2.0, 2.0, 2.0])

    def test_06_dag_gradient_accumulation_and_zero_grad(self) -> None:
        x = engine.Tensor([1.5, -2.0], shape=(2,), requires_grad=True)
        y = (x * x + x * 3.0).sum()
        y.backward()
        self.assertEqual(x.grad, [6.0, -1.0])
        y.backward()
        self.assertEqual(x.grad, [12.0, -2.0])
        x.zero_grad()
        self.assertIsNone(x.grad)

    def test_07_frozen_tensor_receives_no_grad(self) -> None:
        x = engine.Tensor([1.0, 2.0], shape=(2,), requires_grad=False)
        w = engine.Tensor([3.0, -4.0], shape=(2,), requires_grad=True)
        loss = (x * w).sum()
        loss.backward()
        self.assertIsNone(x.grad)
        self.assertEqual(w.grad, [1.0, 2.0])

    def test_08_shape_utilities_and_invalid_reshape(self) -> None:
        self.assertEqual(engine.numel((2, 3, 4)), 24)
        self.assertEqual(engine.numel(()), 1)
        x = engine.Tensor([1.0, 2.0, 3.0, 4.0], shape=(2, 2))
        with self.assertRaises(ValueError):
            x.reshape((3, 2))


if __name__ == "__main__":
    unittest.main()
