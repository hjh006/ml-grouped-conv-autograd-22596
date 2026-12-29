# Starter Workspace — `ml-grouped-conv-autograd-22596`

Pure Python 3.12 mini autograd Tensor framework (`engine.py`) passing 8 baseline smoke tests (`test_base.py`), with `conv2d(...)` left unimplemented for you to build with full grouped 2D convolution forward/backward, asymmetric padding, independent stride/dilation, and strict channel/dimension validation.

```bash
python3 -m unittest test_base.py -v
python3 engine.py sample.json
```

See `../task.md` for full specification. Use Python 3.12 standard library only.
