"""
Qwen OFT 文本分类训练脚本 - RTX4090 GPU 版
默认使用 GLUE/SST-2，先进行小规模冒烟测试，再支持全量训练。
"""

import argparse
import os
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import torch
from datasets import load_dataset
from peft import OFTConfig, get_peft_model
from sklearn.metrics import accuracy_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Qwen + OFT text classification training")
    parser.add_argument("--model_name", type=str, default="/root/autodl-tmp/qwen/Qwen2___5-1___5B")
    parser.add_argument("--dataset_name", type=str, default="glue")
    parser.add_argument("--dataset_config", type=str, default="sst2")
    parser.add_argument("--text_column", type=str, default="sentence")
    parser.add_argument("--label_column", type=str, default="label")
    parser.add_argument("--train_split", type=str, default="train")
    parser.add_argument("--eval_split", type=str, default="validation")

    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--num_epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--eval_batch_size", type=int, default=4)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--smoke", action="store_true", help="启用小规模冒烟测试")
    parser.add_argument("--max_train_samples", type=int, default=256)
    parser.add_argument("--max_eval_samples", type=int, default=64)

    parser.add_argument("--oft_block_size", type=int, default=64)
    parser.add_argument("--module_dropout", type=float, default=0.1)
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--fp16", action="store_true", help="强制使用 fp16（默认优先 bf16）")

    parser.add_argument("--output_root", type=str, default="./outputs/gpu")

    return parser.parse_args()


def load_data(args):
    if args.dataset_config:
        dataset = load_dataset(args.dataset_name, args.dataset_config)
    else:
        dataset = load_dataset(args.dataset_name)

    if args.train_split not in dataset or args.eval_split not in dataset:
        raise ValueError(
            f"数据集缺少指定 split。可用 split: {list(dataset.keys())}, "
            f"收到 train={args.train_split}, eval={args.eval_split}"
        )

    train_dataset = dataset[args.train_split]
    eval_dataset = dataset[args.eval_split]

    if args.smoke:
        train_size = min(args.max_train_samples, len(train_dataset))
        eval_size = min(args.max_eval_samples, len(eval_dataset))
        train_dataset = train_dataset.shuffle(seed=args.seed).select(range(train_size))
        eval_dataset = eval_dataset.shuffle(seed=args.seed).select(range(eval_size))

    return train_dataset, eval_dataset


def get_num_labels(train_dataset, label_column):
    label_feature = train_dataset.features[label_column]
    if hasattr(label_feature, "num_classes") and label_feature.num_classes is not None:
        return label_feature.num_classes

    labels = train_dataset[label_column]
    return len(set(labels))


def main():
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("未检测到 CUDA 设备。该脚本面向 RTX4090 GPU 训练。")

    use_bf16 = torch.cuda.is_bf16_supported() and not args.fp16
    use_fp16 = args.fp16 or not use_bf16

    output_dir = os.path.join(
        args.output_root,
        f"oft_qwen_sst2_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
    )
    os.makedirs(output_dir, exist_ok=True)

    print(f"🚀 使用设备: {device} ({torch.cuda.get_device_name(0)})")
    print("=" * 50)
    print("📊 实验配置:")
    print(f"   模型: {args.model_name}")
    print(f"   数据集: {args.dataset_name}/{args.dataset_config}")
    print(f"   模式: {'SMOKE' if args.smoke else 'FULL'}")
    print(f"   精度: {'bf16' if use_bf16 else 'fp16'}")
    print(f"   输出目录: {output_dir}")
    print("=" * 50)

    print("\n📂 1. 加载数据集...")
    try:
        train_dataset, eval_dataset = load_data(args)
    except Exception as exc:
        raise RuntimeError(
            "加载数据集失败。当前环境可能无法访问 Hugging Face。\n"
            "请检查网络/代理，或先在可联网环境预下载数据集缓存后再运行。\n"
            f"原始错误: {exc}"
        ) from exc
    num_labels = get_num_labels(train_dataset, args.label_column)

    print("\n🔤 2. 加载 tokenizer...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    except Exception as exc:
        raise RuntimeError(
            "加载 tokenizer 失败。当前环境可能无法访问 Hugging Face 或模型未授权。\n"
            "请检查网络与模型访问权限，必要时先登录: huggingface-cli login\n"
            f"原始错误: {exc}"
        ) from exc
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def tokenize_function(examples):
        return tokenizer(
            examples[args.text_column],
            padding=False,
            truncation=True,
            max_length=args.max_length,
        )

    train_dataset = train_dataset.map(tokenize_function, batched=True)
    eval_dataset = eval_dataset.map(tokenize_function, batched=True)

    train_dataset = train_dataset.rename_column(args.label_column, "labels")
    eval_dataset = eval_dataset.rename_column(args.label_column, "labels")

    columns_to_keep = ["input_ids", "attention_mask", "labels"]
    if "token_type_ids" in train_dataset.column_names:
        columns_to_keep.append("token_type_ids")

    train_dataset = train_dataset.remove_columns(
        [col for col in train_dataset.column_names if col not in columns_to_keep]
    )
    eval_dataset = eval_dataset.remove_columns(
        [col for col in eval_dataset.column_names if col not in columns_to_keep]
    )

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    print("\n🤖 3. 加载 Qwen 分类模型...")
    try:
        model = AutoModelForSequenceClassification.from_pretrained(
            args.model_name,
            num_labels=num_labels,
            trust_remote_code=True,
        )
    except Exception as exc:
        raise RuntimeError(
            "加载模型失败。当前环境可能无法访问 Hugging Face、显存不足，或模型未授权。\n"
            "请确认网络可用、已登录 Hugging Face，并检查 GPU 显存占用。\n"
            f"原始错误: {exc}"
        ) from exc
    model.config.pad_token_id = tokenizer.pad_token_id
    model = model.to(device)

    print("\n🔄 4. 配置 OFT...")
    oft_config = OFTConfig(
        oft_block_size=args.oft_block_size,
        use_cayley_neumann=True,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        module_dropout=args.module_dropout,
        bias="none",
    )

    peft_model = get_peft_model(model, oft_config)
    trainable = peft_model.num_parameters(only_trainable=True)
    total = peft_model.num_parameters()
    print(f"   可训练参数: {trainable/1e6:.2f}M ({trainable/total*100:.2f}%)")

    print("\n⚙️ 5. 配置训练参数...")
    training_args = TrainingArguments(
        output_dir=output_dir,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_train_epochs=args.num_epochs,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=10,
        bf16=use_bf16,
        fp16=use_fp16,
        dataloader_pin_memory=True,
        dataloader_num_workers=4,
        report_to="none",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        greater_is_better=True,
        gradient_checkpointing=args.gradient_checkpointing,
        seed=args.seed,
    )

    def compute_metrics(eval_pred):
        predictions, labels = eval_pred
        predictions = np.argmax(predictions, axis=1)
        return {"accuracy": accuracy_score(labels, predictions)}

    trainer = Trainer(
        model=peft_model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    print("\n🚀 6. 开始训练...")
    train_result = trainer.train()

    print("\n📈 7. 绘制损失曲线...")
    logs = trainer.state.log_history
    train_losses = [log["loss"] for log in logs if "loss" in log]
    eval_accuracies = [log["eval_accuracy"] for log in logs if "eval_accuracy" in log]

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label="Train Loss", marker=".")
    plt.xlabel(f"Logging Steps (per {training_args.logging_steps} steps)")
    plt.ylabel("Loss")
    plt.title("Training Loss")
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(eval_accuracies, marker="o", color="orange")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Evaluation Accuracy")
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(f"{output_dir}/loss_curve.png", dpi=150)
    print(f"   损失曲线已保存: {output_dir}/loss_curve.png")

    final_metrics = trainer.evaluate()

    with open(f"{output_dir}/results.txt", "w") as f:
        f.write(f"设备: {device} ({torch.cuda.get_device_name(0)})\n")
        f.write(f"模型: {args.model_name}\n")
        f.write(f"数据集: {args.dataset_name}/{args.dataset_config}\n")
        f.write(f"模式: {'SMOKE' if args.smoke else 'FULL'}\n")
        f.write(f"训练样本数: {len(train_dataset)}\n")
        f.write(f"验证样本数: {len(eval_dataset)}\n")
        f.write(f"可训练参数: {trainable/1e6:.2f}M\n")
        f.write(f"最终准确率: {final_metrics['eval_accuracy']:.4f}\n")
        f.write(f"训练总耗时: {train_result.metrics['train_runtime']:.2f}秒\n")

    print(f"\n✅ 训练完成！耗时 {train_result.metrics['train_runtime']:.2f}秒")
    print(f"✅ 结果和图表保存在: {output_dir}")


if __name__ == "__main__":
    main()