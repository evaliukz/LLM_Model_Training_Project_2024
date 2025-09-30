# !pip install transformers datasets peft accelerate bitsandbytes

from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer, DataCollatorForLanguageModeling
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from datasets import load_dataset
import torch

# 1. 加载模型和分词器
model_name = "mistralai/Mistral-7B-v0.1"  
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token  # 避免 padding 错误

# 2. 加载并准备基础模型（使用 4-bit 量化以减少显存需求）
base_model = AutoModelForCausalLM.from_pretrained(
    model_name,
    load_in_4bit=True,
    device_map="auto",
    trust_remote_code=True
)

# 3. 配置 LoRA 参数
lora_config = LoraConfig(
    r=8,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],  # 对注意力的 Q/V 层做 LoRA
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

# 4. 准备模型用于 LoRA 微调
model = prepare_model_for_kbit_training(base_model)
model = get_peft_model(model, lora_config)

# 5. 加载或创建训练数据
# 示例数据：你可以替换为内部 FAQ、聊天记录等
dataset = load_dataset("Abirate/english_quotes", split="train[:200]")

def tokenize(example):
    return tokenizer(example["quote"], truncation=True, padding="max_length", max_length=256)

tokenized_dataset = dataset.map(tokenize, batched=True)
data_collator = DataCollatorForLanguageModeling(tokenizer, mlm=False)

# 6. 训练参数设置
training_args = TrainingArguments(
    output_dir="./mistral-lora-finetune",
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    num_train_epochs=3,
    learning_rate=2e-4,
    fp16=True,
    logging_steps=10,
    save_strategy="epoch",
    save_total_limit=2
)

# 7. 启动训练
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    tokenizer=tokenizer,
    data_collator=data_collator
)

trainer.train()

# 8. 保存模型
model.save_pretrained("./mistral-lora-finetune")
tokenizer.save_pretrained("./mistral-lora-finetune")
