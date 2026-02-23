# OFT Mini Project

OFT (Orthogonal Finetuning) 文本分类训练实验项目

## 快速开始

### 环境要求
- Python >= 3.10
- PyTorch >= 2.10.0

### 安装步骤

```bash
# 1. 创建虚拟环境
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# 或
.venv\Scripts\activate  # Windows

# 2. 安装依赖
pip install -e .
```

或使用 uv 更快：
```bash
uv sync
```

### 运行训练

```bash
uv run python train_cpu.py
```

### 运行 GPU 训练（Qwen2.5-1.5B + OFT）

先做小规模冒烟测试（推荐）：

```bash
uv run python train_gpu_qwen_oft.py --smoke --gradient_checkpointing
```

全量训练：

```bash
uv run python train_gpu_qwen_oft.py --gradient_checkpointing
```

如需强制 fp16（默认优先 bf16）：

```bash
uv run python train_gpu_qwen_oft.py --smoke --gradient_checkpointing --fp16
```

## 项目配置

- **模型**：DistilBERT Base Uncased
- **数据集**：SST-2 (情感分类)
- **方法**：OFT (Orthogonal Finetuning)
- **运行时间**：~1-2 分钟（CPU极速验证模式）

GPU 路径（新增）：
- **模型**：Qwen/Qwen2.5-1.5B
- **数据集**：GLUE/SST-2
- **方法**：OFT
- **脚本**：`train_gpu_qwen_oft.py`

## 输出

训练结果保存在 `outputs/` 目录下，包含：
- 模型检查点
- 训练日志
- 评价指标
- loss 曲线图（`loss_curve.png`）
- 结果汇总（`results.txt`）

## 依赖管理

使用 `uv.lock` 文件确保再现性。更新依赖时：
```bash
uv pip compile pyproject.toml
```
