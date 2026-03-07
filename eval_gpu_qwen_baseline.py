"""
Qwen baseline evaluation script (no finetuning).
Evaluates pretrained model directly on GLUE/SST-2 and saves metrics.
"""

import argparse
import os
from datetime import datetime

import numpy as np
import torch
from datasets import load_dataset
from sklearn.metrics import accuracy_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Qwen baseline evaluation on text classification")
    parser.add_argument("--model_name", type=str, default="/root/autodl-tmp/qwen/Qwen2___5-1___5B")
    parser.add_argument("--dataset_name", type=str, default="glue")
    parser.add_argument("--dataset_config", type=str, default="sst2")
    parser.add_argument("--text_column", type=str, default="sentence")
    parser.add_argument("--label_column", type=str, default="label")
    parser.add_argument("--eval_split", type=str, default="validation")

    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--eval_batch_size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--smoke", action="store_true", help="Enable small-scale smoke testing")
    parser.add_argument("--max_eval_samples", type=int, default=64)

    parser.add_argument("--fp16", action="store_true", help="Force using fp16 (defaults to bf16 if supported)")
    parser.add_argument("--output_root", type=str, default="./outputs/gpu_baseline")

    return parser.parse_args()


def get_num_labels(eval_dataset, label_column):
    label_feature = eval_dataset.features[label_column]
    if hasattr(label_feature, "num_classes") and label_feature.num_classes is not None:
        return label_feature.num_classes

    labels = eval_dataset[label_column]
    return len(set(labels))


def main():
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA device not detected. This script is intended for RTX 4090 GPU evaluation.")

    use_bf16 = torch.cuda.is_bf16_supported() and not args.fp16
    use_fp16 = args.fp16 or not use_bf16

    output_dir = os.path.join(
        args.output_root,
        f"baseline_qwen_sst2_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
    )
    os.makedirs(output_dir, exist_ok=True)

    print(f"🚀 Using device: {device} ({torch.cuda.get_device_name(0)})")
    print("=" * 50)
    print("📊 Baseline Config:")
    print(f"   Model: {args.model_name}")
    print(f"   Dataset: {args.dataset_name}/{args.dataset_config}")
    print(f"   Mode: {'SMOKE' if args.smoke else 'FULL'}")
    print(f"   Precision: {'bf16' if use_bf16 else 'fp16'}")
    print(f"   Output Dir: {output_dir}")
    print("=" * 50)

    print("\n📂 1. Loading dataset...")
    if args.dataset_config:
        dataset = load_dataset(args.dataset_name, args.dataset_config)
    else:
        dataset = load_dataset(args.dataset_name)

    if args.eval_split not in dataset:
        raise ValueError(f"Dataset missing eval split '{args.eval_split}'. Available: {list(dataset.keys())}")

    eval_dataset = dataset[args.eval_split]
    if args.smoke:
        eval_size = min(args.max_eval_samples, len(eval_dataset))
        eval_dataset = eval_dataset.shuffle(seed=args.seed).select(range(eval_size))

    num_labels = get_num_labels(eval_dataset, args.label_column)

    print("\n🔤 2. Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def tokenize_function(examples):
        return tokenizer(
            examples[args.text_column],
            padding=False,
            truncation=True,
            max_length=args.max_length,
        )

    eval_dataset = eval_dataset.map(tokenize_function, batched=True)
    eval_dataset = eval_dataset.rename_column(args.label_column, "labels")

    columns_to_keep = ["input_ids", "attention_mask", "labels"]
    if "token_type_ids" in eval_dataset.column_names:
        columns_to_keep.append("token_type_ids")

    eval_dataset = eval_dataset.remove_columns([col for col in eval_dataset.column_names if col not in columns_to_keep])

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    print("\n🤖 3. Loading pretrained model (no finetuning)...")
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=num_labels,
        trust_remote_code=True,
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    model = model.to(device)

    def compute_metrics(eval_pred):
        predictions, labels = eval_pred
        predictions = np.argmax(predictions, axis=1)
        return {"accuracy": accuracy_score(labels, predictions)}

    eval_args = TrainingArguments(
        output_dir=output_dir,
        per_device_eval_batch_size=args.eval_batch_size,
        bf16=use_bf16,
        fp16=use_fp16,
        dataloader_pin_memory=True,
        dataloader_num_workers=4,
        report_to="none",
        do_train=False,
        do_eval=True,
        seed=args.seed,
    )

    trainer = Trainer(
        model=model,
        args=eval_args,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    print("\n📈 4. Running baseline evaluation...")
    metrics = trainer.evaluate()

    with open(f"{output_dir}/results.txt", "w") as f:
        f.write(f"Device: {device} ({torch.cuda.get_device_name(0)})\n")
        f.write(f"Model: {args.model_name}\n")
        f.write(f"Dataset: {args.dataset_name}/{args.dataset_config}\n")
        f.write(f"Mode: {'SMOKE' if args.smoke else 'FULL'}\n")
        f.write(f"Evaluation Samples: {len(eval_dataset)}\n")
        f.write("Method: Baseline (No Finetuning)\n")
        f.write(f"Baseline Accuracy: {metrics['eval_accuracy']:.4f}\n")
        if "eval_loss" in metrics:
            f.write(f"Baseline Eval Loss: {metrics['eval_loss']:.4f}\n")

    print("\n✅ Baseline evaluation completed!")
    print(f"✅ Accuracy: {metrics['eval_accuracy']:.4f}")
    print(f"✅ Results saved to: {output_dir}")


if __name__ == "__main__":
    main()
