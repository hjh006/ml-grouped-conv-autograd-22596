# Instruction — `ml-grouped-conv-autograd-22596`

Implement grouped 2D convolution (`conv2d`) and full reverse-mode autograd gradients in `/workspace/engine.py` per `task.md`:

1. **Grouped 2D Convolution Forward & Exact Channel Routing**:
   - Accept NCHW input `x: (N, C_in, H_in, W_in)`, OIHW `weight: (C_out, C_in // groups, K_h, K_w)`, and optional 1D `bias: (C_out,)`.
   - Route per-group channel slices `g in range(groups)` strictly without cross-group leakage (`ci = g * (C_in // groups) + ci_local`, `co = g * (C_out // groups) + co_local`).
   - **Mandatory Canonical Check (Bid #87402)**: 2-channel input split into 2 groups (`groups=2`), `1×1` single-point kernels with weights `[2, 3]`, input `[4, 5]` → forward output MUST be `[8, 15]`; with upstream gradient `[1, 1]`, input gradient MUST be `[2, 3]` (and weight gradient `[4, 5]`).
2. **Asymmetric Padding & Independent Stride/Dilation**:
   - Support `padding` as `int`, 2-tuple `(pad_h, pad_w)`, or 4-tuple `(pad_top, pad_bottom, pad_left, pad_right)` (`>= 0`).
   - Support independent `stride` (`int` or `(s_h, s_w)`, `>= 1`) and `dilation` (`int` or `(d_h, d_w)`, `>= 1`).
   - Compute exact output size `H_out = (H_in + pad_top + pad_bottom - d_h * (K_h - 1) - 1) // s_h + 1` and `W_out = (W_in + pad_left + pad_right - d_w * (K_w - 1) - 1) // s_w + 1`.
3. **Exact Analytic Gradients (`grad_input`, `grad_weight`, `grad_bias`) & DAG Accumulation**:
   - Accumulate all valid receptive-field gradient contributions across overlapping regions and shared DAG paths (`+=` on residual skips, stacked `conv2d -> relu -> conv2d`, shared weights, and repeated `backward()`).
   - Preserve exact zero gradients on unvisited remainder/dilated-hole pixels and never allocate gradients on `requires_grad=False` tensors while still backpropagating to trainable ancestors.
4. **Strict Validation**:
   - Raise `ValueError` with a clear reason on invalid ranks, `bool`/non-int or out-of-range `groups`/`stride`/`dilation`/`padding`, bad tuple arity, `C_in % groups != 0`, `C_out % groups != 0`, `weight.shape[1] != C_in // groups`, `bias.shape[0] != C_out`, zero/negative dimensions, or non-positive output spatial dimensions (`H_out <= 0` or `W_out <= 0`).

Verify via `python3 -m unittest test_base.py -v` and `python3 engine.py sample.json`. Use Python 3.12 standard library only (no `numpy`, `torch`, `scipy`, etc.); edit only `/workspace/engine.py`.
