# Isolated Blind Model Trial — Order #22596 / Bid #87402

- **Model / Runner**: Antigravity Isolated Blind Subagent (Gemini series, `TypeName=self`, `Model=inherit`)
- **Subagent Session ID**: `d068eded6f1287f0a052d977ff5730e9`
- **Isolation Boundary**: Executed exclusively inside `/tmp/blind_trial_22596` containing ONLY `instruction.md`, `task.md`, and `starter/*` (zero access to `solution/`, `answer/`, `tests/`, `verify/`, `RUBRIC.md`, or `verify.py`).
- **Scoring Integrity**: Unedited candidate `trial/engine.py` evaluated verbatim via offline `--network=none` Docker image `b6-22596:latest` and host verifier.

---

# Engineering Notes — Blind Trial Order #22596 (`ml-grouped-conv-autograd-22596`)

## Summary of Changes

- Edited `/tmp/blind_trial_22596/starter/engine.py` (pure Python 3.12 standard library only; `starter/test_base.py` untouched):
  - Added strict parameter normalizers `_normalize_conv_pair` (for `stride` and `dilation`, `>= 1`) and `_normalize_conv_padding` (for `int`, 2-tuple/list `(pad_h, pad_w)`, and 4-tuple/list `(pad_top, pad_bottom, pad_left, pad_right)`, all `>= 0`). Both reject `bool`, floats, strings, bytes, `None`, and invalid tuple/list arities with descriptive `ValueError` messages.
  - Implemented `conv2d(x, weight, bias=None, stride=1, padding=0, dilation=1, groups=1)`:
    - **Validation**: Enforces all 10 specification checks (strict `Tensor` types, 4D/4D/1D ranks, strictly positive dimensions in `x` and `weight`, strict `int` `groups >= 1`, divisibility `C_in % groups == 0` and `C_out % groups == 0`, `weight.shape[1] == C_in // groups`, `bias.shape[0] == C_out`, and positive output spatial dimensions with effective kernel `d * (K - 1) + 1 <= padded_size`).
    - **Precomputed Spatial Tap Table (`valid_spatial`)**: Precomputes in-bounds `(kh * K_w + kw, ih * W_in + iw)` index pairs once per output spatial coordinate `(oh, ow)` using `ih = oh * s_h - pad_top + kh * d_h` and `iw = ow * s_w - pad_left + kw * d_w` filtered by `0 <= ih < H_in` and `0 <= iw < W_in`. This eliminates inner-loop bounds branches and prevents negative-index wrap-around while naturally handling pure-padding output pixels (`valid_spatial[out_pos] == []`), strided remainders, and dilated holes.
    - **Exact Grouped Forward & Analytic Backward**: Routes channels strictly per group (`ci = g * (C_in // groups) + ci_local`, `co = g * (C_out // groups) + co_local`). Captures defensive snapshots of `x.data` and `weight.data` when `requires_grad` is active, allocates gradients only for inputs with `requires_grad=True`, sums `g_out` over all `(n, oh, ow)` for `grad_bias` (including pure-padding output sites), and accumulates (`+=`) all overlapping receptive-field contributions into `grad_input` and `grad_weight` while leaving unvisited pixels at exact `+0.0`.
  - Hardened `_execute_op` for `"conv2d"` so unknown or non-string tensor references raise `ValueError` cleanly under `run(payload)`.

## Verification

- `python3 engine.py sample.json` (in `/tmp/blind_trial_22596/starter`):
  - Bid #87402 canonical check passed: `y = [8.0, 15.0]`, `x.grad = [2.0, 3.0]`, `w.grad = [4.0, 5.0]`.
- `python3 -m unittest test_base.py -v` (in `/tmp/blind_trial_22596/starter`): **8/8 passed**.
- `python3 -m unittest /tmp/blind_trial_22596/test_self.py -v` (in `/tmp/blind_trial_22596`): **19/19 passed**, covering:
  - Canonical Bid #87402 across Python API, `run()`, and CLI.
  - Zero cross-group leakage and split-group equivalence against independent `groups=1` convolutions (`< 1e-12`).
  - Independent 7-loop naive forward reference, adjoint identity `<A x, g> == <x, A^T g> == <w, B^T g>`, and explicit basis-column transposed linear maps `A^T g_out` and `B^T g_out` (`< 1e-12`).
  - Central finite-difference checks (`eps = 1e-6`, `< 1e-7`) across deterministic configs and 20 randomized fuzz configs covering grouped, depthwise, asymmetric 4-tuple padding, independent stride/dilation, and bias on/off.
  - Exact `+0.0` gradients on strided remainder pixels, dilated holes, missed pixels, pure-padding outputs, and no negative-index wrap-around.
  - Complete `requires_grad` matrix, propagation through frozen intermediate layers without allocating frozen `.grad`, residual skips, stacked `conv2d -> relu -> conv2d`, shared weights, self-conv (`conv2d(t, t)`), repeated `backward()`, `zero_grad()`, and end-to-end MSE descent step.
  - Exhaustive `ValueError` checks across all 10 validation rules (direct API and `run(payload)`) and bitwise determinism across repeated runs.
