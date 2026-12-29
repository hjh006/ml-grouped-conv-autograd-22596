# Reference Implementation Notes — Order #22596 / Bid #87402 (`ml-grouped-conv-autograd-22596`)

## Key Engineering Decisions
1. **Strict Parameter Normalization & Validation (`_normalize_pair`, `_normalize_padding`, `_validate_conv2d_args`)**:
   - Rejects Python `bool` values (`isinstance(True, int)` trap) via `_is_strict_int`.
   - Supports `padding` as `int`, 2-tuple `(pad_h, pad_w)`, or asymmetric 4-tuple `(pad_top, pad_bottom, pad_left, pad_right)` (`>= 0`).
   - Supports independent `stride` `(s_h, s_w)` and `dilation` `(d_h, d_w)` (`>= 1`).
   - Enforces 4D NCHW `x`, 4D OIHW `weight`, optional 1D `bias`, strictly positive dimensions, `C_in % groups == 0`, `C_out % groups == 0`, `weight.shape[1] == C_in // groups`, `bias.shape[0] == C_out`, and positive output spatial dimensions `H_out > 0, W_out > 0` under `H_out = (H_in + pad_top + pad_bottom - d_h * (K_h - 1) - 1) // s_h + 1`.
2. **Exact Flat-Buffer Grouped Forward Pass (`_conv2d_forward`)**:
   - Computes IEEE-754 float64 grouped 2D cross-correlation over `g in range(groups)` with channel slices `cin_base = g * (C_in // groups)` and `cout_base = g * (C_out // groups)`, applying bounds checks `0 <= ih < H_in` and `0 <= iw < W_in` directly on `ih = oh * s_h - pad_top + kh * d_h` and `iw = ow * s_w - pad_left + kw * d_w`.
3. **Exact Analytic Adjoint Backward Pass (`_conv2d_backward`)**:
   - Computes `grad_input`, `grad_weight`, and `grad_bias` only for operands with `requires_grad=True`, preserving `None` on frozen operands while still propagating upstream gradients through frozen layers to trainable ancestors.
   - Integrates with `Tensor.backward()` topological DAG accumulation (`+=`) so residual skips, multi-layer `conv2d -> relu -> conv2d`, shared weights, and repeated backward calls accumulate exact gradients verified to `< 1e-6` against central finite differences.
