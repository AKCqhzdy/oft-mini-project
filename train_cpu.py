"""
OFT文本分类训练脚本 - CPU极速验证版 (冒烟测试)
只需 1-2 分钟即可跑完，专用于验证流程和生成图表
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from datasets import load_dataset
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding
)
from peft import OFTConfig, get_peft_model
import evaluate
import os
from datetime import datetime

# ==================== 自动检测设备 ====================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🚀 使用设备: {device}")
print("="*50)

# ==================== CPU极速测试配置 ====================
MODEL_NAME = "distilbert-base-uncased"  
DATASET_NAME = "sst2"  
BATCH_SIZE = 8  
LEARNING_RATE = 3e-4
NUM_EPOCHS = 3           # 截断数据后跑3轮极快，方便画图
MAX_LENGTH = 128
OFT_BLOCK_SIZE = 64

# === 关键修改：只用极少量数据验证流程 ===
NUM_TRAIN_SAMPLES = 100  # 只取100条训练
NUM_EVAL_SAMPLES = 20    # 只取20条验证

OUTPUT_DIR = f"./outputs/cpu/oft_results_{DATASET_NAME}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print(f"📊 实验配置 (极速验证模式):")
print(f"   模型: {MODEL_NAME}")
print(f"   训练集数量: {NUM_TRAIN_SAMPLES} 条 (截断测试)")
print(f"   Epochs: {NUM_EPOCHS}")
print("="*50)

# ==================== 加载数据 ====================
print("\n📂 1. 加载数据集并截断...")
dataset = load_dataset(DATASET_NAME)
num_labels = 2
text_column = "sentence"

# ==================== 加载tokenizer ====================
print("\n🔤 2. 加载tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize_function(examples):
    return tokenizer(
        examples[text_column], 
        padding=False, 
        truncation=True, 
        max_length=MAX_LENGTH
    )

tokenized_dataset = dataset.map(tokenize_function, batched=True)

# === 核心修改：截取数据集 ===
small_train_dataset = tokenized_dataset["train"].shuffle(seed=42).select(range(NUM_TRAIN_SAMPLES))
small_eval_dataset = tokenized_dataset["validation"].shuffle(seed=42).select(range(NUM_EVAL_SAMPLES))

data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

# ==================== 加载模型 ====================
print("\n🤖 3. 加载预训练模型...")
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME, 
    num_labels=num_labels
)
model = model.to(device)

# ==================== 配置OFT ====================
print("\n🔄 4. 配置OFT...")
oft_config = OFTConfig(
    oft_block_size=OFT_BLOCK_SIZE,
    use_cayley_neumann=True,  
    target_modules=["q_lin", "v_lin", "k_lin"],
    module_dropout=0.1,
    bias="none"
)

peft_model = get_peft_model(model, oft_config)
trainable = peft_model.num_parameters(only_trainable=True)
total = peft_model.num_parameters()
print(f"   可训练参数: {trainable/1e6:.2f}M ({trainable/total*100:.2f}%)")

# ==================== CPU优化的训练参数 ====================
print("\n⚙️ 5. 配置训练参数...")
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    learning_rate=LEARNING_RATE,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE * 2,
    num_train_epochs=NUM_EPOCHS,
    weight_decay=0.01,
    eval_strategy="epoch",
    save_strategy="epoch",
    logging_steps=5,         # 关键修改：步数变少了，日志记录频率要调高才能画出图
    fp16=False,  
    dataloader_pin_memory=False,  
    dataloader_num_workers=0,  
    report_to="none",
    save_total_limit=1,
)

# ==================== 评估指标 ====================
accuracy_metric = evaluate.load("accuracy")

def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    return accuracy_metric.compute(predictions=predictions, references=labels)

# ==================== 创建Trainer ====================
trainer = Trainer(
    model=peft_model,
    args=training_args,
    train_dataset=small_train_dataset,  # 使用截断后的数据集
    eval_dataset=small_eval_dataset,    # 使用截断后的数据集
    processing_class=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

# ==================== 开始训练 ====================
print(f"\n🚀 6. 开始极速训练（预计 1 分钟）...")
train_result = trainer.train()

# ==================== 绘制损失曲线 ====================
print("\n📈 7. 绘制损失曲线...")
logs = trainer.state.log_history
train_losses = [log['loss'] for log in logs if 'loss' in log]
eval_accuracies = [log['eval_accuracy'] for log in logs if 'eval_accuracy' in log]

plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(train_losses, label='Train Loss', marker='.')
plt.xlabel(f'Logging Steps (per {training_args.logging_steps} steps)')
plt.ylabel('Loss')
plt.title('Training Loss')
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(eval_accuracies, marker='o', color='orange')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.title('Evaluation Accuracy')
plt.grid(True)

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/loss_curve.png", dpi=150)
print(f"   损失曲线已保存: {OUTPUT_DIR}/loss_curve.png")

# ==================== 最终评估 ====================
final_metrics = trainer.evaluate()

# 保存结果
with open(f"{OUTPUT_DIR}/results.txt", "w") as f:
    f.write(f"设备: {device}\n")
    f.write(f"模型: {MODEL_NAME}\n")
    f.write(f"测试数据量: 训练{NUM_TRAIN_SAMPLES}条, 验证{NUM_EVAL_SAMPLES}条\n")
    f.write(f"可训练参数: {trainable/1e6:.2f}M\n")
    f.write(f"最终准确率: {final_metrics['eval_accuracy']:.4f}\n")
    f.write(f"训练总耗时: {train_result.metrics['train_runtime']:.2f}秒\n")

print(f"\n✅ 测试流程跑通！耗时 {train_result.metrics['train_runtime']:.2f}秒")
print(f"✅ 结果和图表保存在: {OUTPUT_DIR}")