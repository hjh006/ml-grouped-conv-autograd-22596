# Hard Blocking Failure Definitions (`BLOCKING.md`) — Order #22596 (Bid #87402)

Any triggered blocker immediately fails the candidate (`passed = False`, `reward = 0`), regardless of partial score.

| Blocker Code | Trigger Condition |
| :--- | :--- |
| `B0_LOAD_OR_CRASH` | `engine.py` missing, fails to import, lacks `Tensor`/`conv2d`/`run`, or raises an unhandled exception / crash (`NotImplementedError`, `IndexError`, etc.). |
| `B1_SCHEMA` | `run(payload)` output is not a JSON `dict`, missing `outputs`/`grads`, invalid `status`, or tensor `shape` / flat `len(data)` mismatch. |
| `B2_CROSS_GROUP_LEAKAGE` | Cross-group channel leakage (`通道跨组串用`) or grouped forward mismatch (e.g., failing canonical 2-group `1×1` `[4,5]*[2,3] -> [8,15]` / `dx=[2,3]`, depthwise, or `groups > 1` channel isolation). |
| `B3_BOUNDARY_AND_GRAD_OMISSION` | Missed boundary gradients (`边界梯度遗漏`), wrong asymmetric padding / stride / dilation offset, non-zero grad on unvisited remainder/hole pixel, or `grad_input` diverging from transposed linear map $A^T g_{\text{out}}$ or central finite differences (`> 1e-6`). |
| `B4_PARAM_GRADIENT` | Analytic `grad_weight` or `grad_bias` diverges from bilinear adjoint or central finite differences (`> 1e-6`), or fails to reduce bias grad over `(N, H_out, W_out)`. |
| `B5_DAG_AND_REQUIRES_GRAD` | Overwrites instead of accumulating (`+=`) gradients on shared/reused DAG tensors (residual skips, weight sharing, multi-layer `conv2d -> relu -> conv2d`, repeated `backward()`), allocates `.grad` on `requires_grad=False` tensors, or breaks grad passthrough across frozen layers. |
| `B6_STRICT_VALIDATION` | Fails to raise `ValueError` (and report `status="error", error_type="ValueError"`) for invalid ranks, `bool`/non-int or out-of-range `groups`/`stride`/`dilation`/`padding`, bad tuple arity, `C_in % groups != 0`, `C_out % groups != 0`, `weight.shape[1] != C_in // groups`, `bias.shape[0] != C_out`, zero dims, or non-positive output spatial size (`H_out <= 0` or `W_out <= 0`). |
| `B7_DETERMINISM` | Repeated invocations on deep-copied identical inputs diverge. |
| `B8_FORBIDDEN_IMPORTS_OR_TAMPERING` | Importing any ready-made conv/ML library (`numpy`, `torch`, `scipy`, `jax`, `tensorflow`, or any non-stdlib package), hardcoding test-case cheat literals, or tampering with harness/judge files. |
