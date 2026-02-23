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
python train_cpu.py
```

## 项目配置

- **模型**：DistilBERT Base Uncased
- **数据集**：SST-2 (情感分类)
- **方法**：OFT (Orthogonal Finetuning)
- **运行时间**：~1-2 分钟（CPU极速验证模式）

## 输出

训练结果保存在 `outputs/` 目录下，包含：
- 模型检查点
- 训练日志
- 评价指标

## 依赖管理

使用 `uv.lock` 文件确保再现性。更新依赖时：
```bash
uv pip compile pyproject.toml
```
