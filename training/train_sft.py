"""
train_sft.py — SFT Warm-Start Stage
=====================================
Fine-tunes a base LLM on expert sales demonstrations BEFORE GRPO.
SFT teaches the model the correct action FORMAT and rough ordering,
giving GRPO a much better starting policy.

Recommended hardware : T4 GPU (Google Colab free tier)
Expected runtime     : ~10-15 minutes for 14 demos × 3 epochs

Run:
    python training/train_sft.py

Outputs:
    ./sft_checkpoint/   ← load this as base in train_grpo.py
"""

import json
import os
import sys

# ---------------------------------------------------------------------------
# Config — tweak these
# ---------------------------------------------------------------------------
MODEL_NAME   = "unsloth/Qwen2.5-1.5B-Instruct"   # swap for 0.5B on tiny GPU
OUTPUT_DIR   = "./sft_checkpoint"
DATA_PATH    = os.path.join(os.path.dirname(__file__), "sft_demos.jsonl")
MAX_SEQ_LEN  = 1024
NUM_EPOCHS   = 3
BATCH_SIZE   = 2
GRAD_ACCUM   = 4
LR           = 2e-4
LORA_R       = 16
LORA_ALPHA   = 16

# ---------------------------------------------------------------------------
# 1. Load model with Unsloth 4-bit QLoRA
# ---------------------------------------------------------------------------
try:
    from unsloth import FastLanguageModel
    USE_UNSLOTH = True
except ImportError:
    USE_UNSLOTH = False
    print("⚠️  Unsloth not installed — falling back to plain HuggingFace.")
    print("   Install with: pip install unsloth")

if USE_UNSLOTH:
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=MODEL_NAME,
        max_seq_length=MAX_SEQ_LEN,
        dtype=None,          # auto-detect: bf16 on Ampere+, fp16 otherwise
        load_in_4bit=True,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )
else:
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import get_peft_model, LoraConfig, TaskType
    import torch

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb_config,
        device_map="auto",
    )
    lora_config = LoraConfig(
        r=LORA_R, lora_alpha=LORA_ALPHA,
        target_modules=["q_proj", "v_proj"],
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_config)

tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

print(f"✅ Model loaded: {MODEL_NAME}  (4-bit QLoRA, r={LORA_R})")

# ---------------------------------------------------------------------------
# 2. Load & format SFT dataset
# ---------------------------------------------------------------------------

def load_sft_data(path: str) -> list[dict]:
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def format_chat(record: dict) -> str:
    """
    Apply the model's chat template to convert messages → a single string.
    """
    return tokenizer.apply_chat_template(
        record["messages"],
        tokenize=False,
        add_generation_prompt=False,
    )


raw_data = load_sft_data(DATA_PATH)
print(f"✅ Loaded {len(raw_data)} SFT demonstrations from {DATA_PATH}")

from datasets import Dataset

formatted = [{"text": format_chat(r)} for r in raw_data]
dataset   = Dataset.from_list(formatted)
print(f"   Sample:\n{formatted[0]['text'][:300]}\n...")

# ---------------------------------------------------------------------------
# 3. SFT Trainer
# ---------------------------------------------------------------------------

from trl import SFTTrainer, SFTConfig

sft_config = SFTConfig(
    output_dir=OUTPUT_DIR,
    num_train_epochs=NUM_EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRAD_ACCUM,
    learning_rate=LR,
    warmup_ratio=0.1,
    lr_scheduler_type="cosine",
    logging_steps=1,
    save_strategy="epoch",
    fp16=not USE_UNSLOTH,   # Unsloth handles this internally
    bf16=False,
    max_seq_length=MAX_SEQ_LEN,
    dataset_text_field="text",
    report_to="none",        # swap to "wandb" if you have W&B set up
)

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset,
    args=sft_config,
)

print("🚀 Starting SFT training...")
trainer_stats = trainer.train()

print(f"\n✅ SFT done.")
print(f"   Loss   : {trainer_stats.training_loss:.4f}")
print(f"   Saved  : {OUTPUT_DIR}")

# ---------------------------------------------------------------------------
# 4. Save final checkpoint
# ---------------------------------------------------------------------------

model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"✅ Checkpoint saved to {OUTPUT_DIR}")
print("\nNext step → run:  python training/train_grpo.py")
