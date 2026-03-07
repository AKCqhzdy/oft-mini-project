# OFT Mini Project

Parameter-efficient finetuning of a pretrained Qwen model using OFT (Orthogonal Finetuning) on GLUE/SST-2 sentiment classification.

## Project Scope

- **Foundation model**: Qwen2.5-1.5B (local path by default)
- **Downstream task**: Binary sentiment classification (SST-2)
- **Method**: OFT via PEFT
- **Hardware**: Single RTX 4090

## Environment Setup

### Requirements

- Python >= 3.10
- CUDA-enabled PyTorch environment

### Install

```bash
uv sync
```

Or with pip:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

## Scripts

- `train_gpu_qwen_oft.py`: OFT finetuning + evaluation + loss/accuracy curves
- `eval_gpu_qwen_baseline.py`: baseline evaluation only (no training)

## Reproduction Commands

### 1) Baseline (Before Finetuning, No Training)

```bash
uv run python eval_gpu_qwen_baseline.py
```

Quick smoke test:

```bash
uv run python eval_gpu_qwen_baseline.py --smoke
```

### 2) OFT Finetuning

Full training:

```bash
uv run python train_gpu_qwen_oft.py --gradient_checkpointing
```

Smoke test:

```bash
uv run python train_gpu_qwen_oft.py --smoke --gradient_checkpointing
```

Force fp16:

```bash
uv run python train_gpu_qwen_oft.py --gradient_checkpointing --fp16
```

## Current Default Hyperparameters (OFT)

- `learning_rate=1e-4`
- `weight_decay=0.05`
- `warmup_ratio=0.06`
- `num_epochs=3`
- `oft_block_size=32`
- `module_dropout=0.05`
- `early_stopping_patience=1`

## Output Artifacts

Outputs are stored under `outputs/`:

- Training checkpoints
- `loss_curve.png` (train loss + eval accuracy)
- `results.txt` (final metrics summary)
- `trainer_state.json` in checkpoints (full logging history)

## Experimental Snapshot

From completed runs in this repo:

- Previous OFT run (`oft_qwen_sst2_20260301_103721`): final accuracy **0.9622**
- Updated OFT run (`oft_qwen_sst2_20260301_125528`): final accuracy **0.9667**
- Absolute improvement: **+0.45%**

## Notes

- The default model path is local: `/root/autodl-tmp/qwen/Qwen2___5-1___5B`.
- If your model path differs, pass `--model_name <your_path_or_hf_id>`.
- For report writing, use baseline results from `eval_gpu_qwen_baseline.py` and finetuned results from `train_gpu_qwen_oft.py`.
