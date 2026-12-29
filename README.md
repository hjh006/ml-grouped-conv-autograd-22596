# `ml-grouped-conv-autograd-22596` (ClawHunt Order #22596 · Bid #87402)

**选题**：《小型张量框架分组卷积与输入梯度，非对称 padding、独立 stride/dilation、通道/维度检查》（B6 Feature Implementation · 机器学习框架 · 专家 · `#13583`）  
**运行环境**：Python 3.12 纯标准库离线 Harbor v1.0 工程（`network = false`），Linux & Docker 离线复验。

## 仓库结构
- `task.toml`, `instruction.md`, `task.md`: 完整任务规范（含原标「2 通道输入分 2 组、1×1 核权重 `[2, 3]`、输入 `[4, 5]` → 输出 `[8, 15]`、上游梯度全 `1` → 输入梯度 `[2, 3]`」及非对称 4 元组 padding、独立 stride/dilation、分组映射、重叠感受野梯度累加与严格参数校验）
- `environment/Dockerfile`, `ENVIRONMENT.md`: 离线 `python:3.12-slim` 容器（`b6-22596:latest`）
- `starter/`: 含完整迷你自动求导 `Tensor` 与 `conv2d` 桩函数的起始工程 `engine.py`、规范样例 `sample.json`、`SEED.txt` 与 8 项基线测试 `test_base.py`
- `solution/`: 规范对齐参考解 `engine.py`、25 项自测 `test.py`、`answer.patch`、`solve.sh`、`notes.md`
- `tests/`: 独立显式线性映射 + 转置线性映射 + 中心差分双重校验 Oracle (`oracle.py`)、52 项隐藏评测场景 (`cases.py`)、故意越界负对照实现 (`negative_boundary_engine.py`)、10 项语义变异体 (`mutation.json`)、六维 100 分可执行 Rubric 与 9 项阻断评测器 (`runner.py`)、Harbor 入口 (`test.sh`)
- `RUBRIC.md`, `BLOCKING.md`, `SOURCES.md`, `verify.py`, `report.json`, `conv_map.csv`, `SHA256SUMS`
- `evidence/`: 宿主机 + 离线 Docker 容器双对照、`report.json`、`conv_map.csv` 及变异测试实跑日志

## 一键复现命令
```bash
python3 verify.py --all --report-out evidence/report.json
bash tests/test.sh solution
sha256sum -c SHA256SUMS
```
