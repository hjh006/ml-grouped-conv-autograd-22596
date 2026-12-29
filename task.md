# 小型张量框架分组卷积与输入梯度（Order #22596 / Bid #87402）

## Overview

You are given a pure Python 3.12 mini autograd tensor framework (`starter/engine.py`) with a working `Tensor` class (`add`, `sub`, `mul`, `relu`, `sum`, `reshape`, `backward`, `zero_grad`) and JSON graph runner `run(payload)` that passes all 8 baseline tests in `starter/test_base.py`. However, `conv2d(...)` is unimplemented.

Implement production-grade **Grouped 2D Convolution (`conv2d`) forward pass, exact analytic backward pass (`grad_input`, `grad_weight`, `grad_bias`), asymmetric padding, independent stride/dilation, and strict channel/dimension validation** in **`engine.py`** using **Python 3.12 standard library only** (zero third-party packages such as `numpy`, `torch`, or `scipy`).

## Mandatory Canonical Example (Bid #87402)

- Input `x` of shape `(1, 2, 1, 1)` with values `[4.0, 5.0]` (`requires_grad=True`), split into **`groups = 2`**.
- Weight `w` of shape `(2, 1, 1, 1)` with single-point `1×1` kernel weights `[2.0, 3.0]` (`requires_grad=True`), `bias = None`, `stride = 1`, `padding = 0`, `dilation = 1`.
- **Forward output** `y` of shape `(1, 2, 1, 1)` MUST equal **`[8.0, 15.0]`** (group 0: `4 * 2 = 8`; group 1: `5 * 3 = 15`, zero cross-group leakage).
- With upstream gradient `grad_output = [1.0, 1.0]`, **input gradient** `x.grad` MUST equal **`[2.0, 3.0]`** and **weight gradient** `w.grad` MUST equal **`[4.0, 5.0]`**.
- This exact scenario is preloaded in `starter/sample.json` (`python3 engine.py sample.json`).

## Public Python API & JSON Graph Contract

### `conv2d` Signature
```python
def conv2d(
    x: Tensor,
    weight: Tensor,
    bias: Tensor | None = None,
    stride: int | tuple[int, int] | list[int] = 1,
    padding: int | tuple[int, int] | tuple[int, int, int, int] | list[int] = 0,
    dilation: int | tuple[int, int] | list[int] = 1,
    groups: int = 1,
) -> Tensor:
```

### Tensor Shapes & Parameter Normalization
- `x`: 4D NCHW `(N, C_in, H_in, W_in)` (flat row-major IEEE-754 float64 `list[float]`).
- `weight`: 4D OIHW `(C_out, C_in // groups, K_h, K_w)`.
- `bias` (optional): 1D `(C_out,)`.
- `padding`:
  - `int` `p` → `(p, p, p, p)`
  - 2-tuple/list `(pad_h, pad_w)` → `(pad_h, pad_h, pad_w, pad_w)`
  - 4-tuple/list `(pad_top, pad_bottom, pad_left, pad_right)` (asymmetric zero padding, all `>= 0`)
- `stride`: `int` `s` → `(s, s)`, or 2-tuple/list `(s_h, s_w)` (all `>= 1`).
- `dilation`: `int` `d` → `(d, d)`, or 2-tuple/list `(d_h, d_w)` (all `>= 1`).
- `groups`: strict `int >= 1`.

### Exact Output Spatial Dimensions
```text
H_out = (H_in + pad_top + pad_bottom - d_h * (K_h - 1) - 1) // s_h + 1
W_out = (W_in + pad_left + pad_right - d_w * (K_w - 1) - 1) // s_w + 1
```
Output shape is `(N, C_out, H_out, W_out)`.

### Per-Group Input Index Mapping & Forward Equation
For `g in range(groups)`, let `c_in_g = C_in // groups` and `c_out_g = C_out // groups`.
For output coordinates `(n, co = g * c_out_g + co_local, oh, ow)`:
- Each tap `(ci_local, kh, kw)` maps to input channel `ci = g * c_in_g + ci_local` and spatial indices:
  - `ih = oh * s_h - pad_top + kh * d_h`
  - `iw = ow * s_w - pad_left + kw * d_w`
- Valid contributions occur strictly when `0 <= ih < H_in` and `0 <= iw < W_in` (out-of-bounds indices are zero-padded and MUST NOT wrap around):
  $$y[n, c_o, o_h, o_w] = b[c_o] + \sum_{c_i^{\text{local}}=0}^{c_{\text{in},g}-1} \sum_{k_h=0}^{K_h-1} \sum_{k_w=0}^{K_w-1} \mathbf{1}_{0 \le i_h < H_{\text{in}},\, 0 \le i_w < W_{\text{in}}} \, x[n, c_i, i_h, i_w] \, w[c_o, c_i^{\text{local}}, k_h, k_w]$$

### Exact Analytic Gradients & Overlapping Receptive-Region Accumulation
Given upstream gradient `g_out` of shape `(N, C_out, H_out, W_out)`:
- **`grad_input`** (computed iff `x.requires_grad` is `True`):
  Accumulate (`+=`) `g_out[n, co, oh, ow] * weight[co, ci_local, kh, kw]` into `grad_x[n, g * c_in_g + ci_local, ih, iw]` for every valid in-bounds `(ih, iw)`. Unvisited remainder or dilated-hole input pixels MUST have exact `0.0` gradient.
- **`grad_weight`** (computed iff `weight.requires_grad` is `True`):
  Accumulate (`+=`) `g_out[n, co, oh, ow] * x[n, g * c_in_g + ci_local, ih, iw]` into `grad_w[co, ci_local, kh, kw]` for every valid in-bounds `(ih, iw)`.
- **`grad_bias`** (computed iff `bias is not None and bias.requires_grad` is `True`):
  Sum `g_out[n, co, oh, ow]` over all `(n, oh, ow)` into `grad_b[co]`.
- **DAG & `requires_grad` Invariants**:
  - Accumulate (`+=`) gradients across shared/reused tensors (residual skips `conv2d(x, w) + x`, multi-layer `conv2d -> relu -> conv2d`, weight sharing across branches, and repeated `backward()` without `zero_grad()`).
  - Never allocate `.grad` on tensors with `requires_grad=False`, while still propagating upstream gradients through frozen layers to trainable ancestors.
  - All gradients MUST agree with both the exact transposed linear map ($A^T g_{\text{out}}$) and central finite differences to `< 1e-6`.

### Strict Validation (Must Raise `ValueError`)
Raise `ValueError` with a descriptive message if ANY of the following holds:
1. `x` rank != 4, `weight` rank != 4, or `bias` (if present) rank != 1.
2. Non-`Tensor` inputs for `x`, `weight`, or non-`None` `bias`.
3. Non-int or `bool` (`True`/`False`) values in `groups`, `stride`, `dilation`, or `padding`.
4. `groups < 1`, `stride < 1`, `dilation < 1`, or `padding < 0`.
5. Invalid tuple/list arity: `stride`/`dilation` not length 2; `padding` not length 2 or 4.
6. `C_in % groups != 0` or `C_out % groups != 0`.
7. `weight.shape[1] != C_in // groups`.
8. `bias is not None` and `bias.shape[0] != C_out`.
9. Any tensor dimension in `x` or `weight` is `<= 0`.
10. Effective kernel `d * (K - 1) + 1` exceeds padded input size (`H_out <= 0` or `W_out <= 0`).

### `run(payload: dict) -> dict` Entrypoint
- Already wired in `starter/engine.py`: builds tensors, executes graph ops (`conv2d`, `add`, `sub`, `mul`, `relu`, `sum`, `reshape`), runs single or multi-step `backward`, and returns:
  - Success: `{"status": "ok", "outputs": {name: {"shape": [...], "data": [...]}}, "grads": {name: {"shape": [...], "data": [...]} | null}}`
  - Validation error: `{"status": "error", "error_type": "ValueError", "error": "<reason>"}`

## Constraints
- Python 3.12 standard library only (`numpy`, `torch`, `scipy`, etc. are strictly forbidden).
- Edit only `engine.py`.
- 100% deterministic across repeated invocations.
