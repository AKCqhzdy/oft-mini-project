# Project Report: OFT Finetuning of Qwen on SST-2

## 1. Overview

This mini-project explores whether Orthogonal Finetuning (OFT) can adapt a pretrained language model to a downstream classification task with a small number of trainable parameters. The base model is Qwen2.5-1.5B, and the downstream task is sentiment classification on GLUE/SST-2.

The report compares model performance before and after OFT finetuning. The baseline run (no downstream training) reaches 0.4908 accuracy, while the OFT model reaches 0.9667 accuracy. This large gap suggests that OFT is effective for this setting.

## 2. Task and Setup

The assignment asks for OFT finetuning on a pretrained model, training curves, and a before/after performance comparison. This repository includes all required parts:

- A baseline evaluation script: eval_gpu_qwen_baseline.py
- An OFT training script: train_gpu_qwen_oft.py
- Saved results, checkpoints, and the loss/accuracy curve

I use SST-2 because it is a clean binary classification benchmark and easy to evaluate with accuracy and validation loss.

## 3. Method

OFT adapters are applied to Qwen attention projection layers (q_proj, k_proj, v_proj, o_proj). The idea is to adapt the model with lightweight orthogonal transformations instead of updating the full parameter set.

Main settings in the final run:

- oft_block_size: 32
- module_dropout: 0.05
- learning_rate: 1e-4
- weight_decay: 0.05
- warmup_ratio: 0.06
- num_epochs: 3
- batch_size: 8
- gradient_accumulation_steps: 4
- early_stopping_patience: 1

Training is done on a single RTX 4090 with bf16 when supported.

## 4. Data and Runs

Dataset: GLUE/SST-2

- Training samples: 67,349
- Validation samples: 872

Runs used in this report:

1. Baseline run (no finetuning)
  outputs/gpu_baseline/baseline_qwen_sst2_20260301_150948

2. Main OFT run
  outputs/gpu/oft_qwen_sst2_20260301_125528

3. Earlier OFT run for reference
  outputs/gpu/oft_qwen_sst2_20260301_103721

## 5. Results

### 5.1 Before vs After

| Setting | Method | Accuracy | Eval Loss | Trainable Params |
|---|---|---:|---:|---:|
| Before finetuning | Pretrained model only | 0.4908 | 3.0213 | 0 |
| After finetuning | Qwen + OFT | 0.9667 | 0.1271 (best epoch) | 2.67M |

Compared with baseline, the final model improves by 47.59 percentage points in accuracy.

### 5.2 Epoch trend in the OFT run

- Epoch 1: accuracy 0.9610, eval loss 0.1308
- Epoch 2: accuracy 0.9667, eval loss 0.1271 (best)
- Epoch 3: accuracy 0.9644, eval loss 0.1440

Validation performance peaks at epoch 2 and slightly drops at epoch 3, which supports the use of early stopping and best-checkpoint loading.

### 5.3 Training curve

The training script saves a figure that includes training loss and validation accuracy:

![OFT training curves](outputs/gpu/oft_qwen_sst2_20260301_125528/loss_curve.png)

From the curve, training loss decreases steadily, while validation accuracy saturates early and fluctuates near its ceiling.

### 5.4 Comparison with an earlier OFT setting

| Run | OFT Trainable Params | Final Accuracy |
|---|---:|---:|
| Earlier OFT run (20260301_103721) | 5.42M | 0.9622 |
| Improved OFT run (20260301_125528) | 2.67M | 0.9667 |

The improved setting reaches higher accuracy with fewer trainable parameters.

## 6. Discussion

The baseline score is close to random for binary classification because the model is evaluated without task-specific training. Once OFT adapters are trained on SST-2, performance improves dramatically.

In this project, OFT gives a strong accuracy result while keeping the trainable parameter count small, which matches the motivation of parameter-efficient finetuning.

I also observe that a more conservative optimization setup (lower learning rate, regularization, and early stopping) gives a more stable and better final result than the earlier run.

## 7. Limitations

- Results are based on a single main seed per configuration.
- Only SST-2 is evaluated.
- There is no full finetuning baseline in this report.

Future work can include multi-seed averages, additional tasks, and a direct comparison with full-model finetuning.

## 8. Conclusion

This mini-project shows that OFT can adapt Qwen2.5-1.5B to SST-2 effectively. The final model reaches 0.9667 accuracy, much better than the no-finetuning baseline at 0.4908, while training only 2.67M parameters.

Overall, OFT is a practical and effective method for resource-aware model adaptation.

## 9. Reproducibility

Install dependencies:

- uv sync

Run baseline:

- uv run python eval_gpu_qwen_baseline.py

Run OFT training:

- uv run python train_gpu_qwen_oft.py --gradient_checkpointing

Main artifacts:

- outputs/gpu_baseline/baseline_qwen_sst2_20260301_150948/results.txt
- outputs/gpu/oft_qwen_sst2_20260301_125528/results.txt
- outputs/gpu/oft_qwen_sst2_20260301_125528/loss_curve.png

## 10. Reference

- Hugging Face PEFT OFT guide: https://huggingface.co/docs/peft/main/en/conceptual_guides/oft
