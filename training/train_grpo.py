"""
train_grpo.py — Full GRPO RL Training
=======================================
Stage 2: loads the SFT checkpoint and fine-tunes with GRPO
         using live rollouts against the SalesPath environment.

Architecture
------------
  SFT checkpoint  →  Unsloth 4-bit QLoRA  →  GRPOTrainer (TRL)
                                                    ↓
                                         SalesPath env (HTTP)
                                         reward = composite score

Recommended hardware : A100 / T4 GPU (Google Colab)
Expected runtime     : ~45-90 min for 200 steps on T4

Run:
    # 1. Start the env server in another terminal:
    #    uvicorn salespath_env.server.app:app --port 7860
    #
    # 2. Then run this script:
    python training/train_grpo.py

Outputs:
    ./grpo_checkpoint/  ← final RL-trained model
    reward_log.jsonl    ← per-step reward components for plotting
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from typing import Any

import torch

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
ENV_URL         = os.environ.get("SALESPATH_ENV_URL", "http://localhost:7860")
SFT_CHECKPOINT  = os.environ.get("SFT_CHECKPOINT", "./sft_checkpoint")
OUTPUT_DIR      = "./grpo_checkpoint"
REWARD_LOG_PATH = "./reward_log.jsonl"

MODEL_NAME      = SFT_CHECKPOINT       # start from SFT weights
MAX_SEQ_LEN     = 1024
LORA_R          = 16
LORA_ALPHA      = 16

# GRPO hyper-parameters
NUM_TRAIN_STEPS     = 200     # increase to 500+ for best results
ROLLOUTS_PER_STEP   = 8       # episodes collected before each gradient update
DIFFICULTY_SCHEDULE = {       # step → difficulty to use for rollouts
    0:   1,
    50:  2,
    100: 3,
    150: 4,
}
LR              = 5e-6
KL_COEFF        = 0.05        # keep close to SFT policy
GRAD_ACCUM      = 4
BATCH_SIZE      = 2

REPORT_TO       = "none"      # swap to "wandb" for live reward curves

# ---------------------------------------------------------------------------
# 1. Load model (Unsloth 4-bit QLoRA)
# ---------------------------------------------------------------------------

try:
    from unsloth import FastLanguageModel
    USE_UNSLOTH = True
except ImportError:
    USE_UNSLOTH = False
    print("⚠️  Unsloth not found — falling back to HuggingFace transformers.")

if USE_UNSLOTH:
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=MODEL_NAME,
        max_seq_length=MAX_SEQ_LEN,
        dtype=None,
        load_in_4bit=True,
    )
    
    # If the model is already a PEFT model (e.g. loaded from SFT checkpoint),
    # we don't need to add new LoRA adapters. Unsloth will throw an error if we try.
    is_peft = hasattr(model, "peft_config") or "PeftModel" in str(type(model))
    
    if not is_peft:
        model = FastLanguageModel.get_peft_model(
            model,
            r=LORA_R,
            lora_alpha=LORA_ALPHA,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"],
            lora_dropout=0.0,
            bias="none",
            use_gradient_checkpointing="unsloth",
            random_state=42,
        )
    else:
        print("✅ Loaded existing PEFT adapters from checkpoint.")
else:
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import get_peft_model, LoraConfig, TaskType

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, quantization_config=bnb, device_map="auto"
    )
    model = get_peft_model(model, LoraConfig(
        r=LORA_R, lora_alpha=LORA_ALPHA,
        target_modules=["q_proj", "v_proj"],
        task_type=TaskType.CAUSAL_LM,
    ))

tokenizer.pad_token     = tokenizer.eos_token
tokenizer.padding_side  = "right"
print(f"✅ Model loaded from: {MODEL_NAME}")

# ---------------------------------------------------------------------------
# 2. Environment client
# ---------------------------------------------------------------------------

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from salespath_env.client import SalesPathClient

client = SalesPathClient(ENV_URL)
print(f"✅ Connected to env at {ENV_URL}  →  {client.health()}")

# ---------------------------------------------------------------------------
# 3. Prompt / action helpers
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are a professional B2B sales agent. "
    "Follow the correct sales process to close deals.\n"
    "Always respond with exactly ONE action in this format:\n"
    "ACTION: <ACTION_TYPE>\n"
    "CONTENT: <your message>\n\n"
    "Valid actions: PROSPECT, QUALIFY, PRESENT, HANDLE_OBJECTION, "
    "OFFER_DEMO, NEGOTIATE, CLOSE, FOLLOW_UP, DISQUALIFY"
)

ACTION_RE = re.compile(
    r"ACTION:\s*([A-Z_]+)\s*\nCONTENT:\s*(.+)",
    re.DOTALL,
)


def obs_to_user_message(obs: dict, stage: str, turn: int) -> str:
    parts = [obs.get("prospect_response", "")]
    if obs.get("steps_completed"):
        parts.append(f"Steps completed: {', '.join(obs['steps_completed'])}")
    if obs.get("constraints_violated"):
        parts.append(f"⚠ Violations: {', '.join(obs['constraints_violated'])}")
    parts.append(f"[Stage: {stage} | Turn: {turn}]")
    return "\n".join(parts)


def parse_action(text: str) -> tuple[str, str]:
    """Extract (action_type, content) from model output."""
    m = ACTION_RE.search(text.strip())
    if m:
        return m.group(1).strip(), m.group(2).strip()
    # Fallback: if the model doesn't follow format, treat whole text as QUALIFY
    return "QUALIFY", text.strip()


def generate_action(messages: list[dict]) -> str:
    """Run one forward pass; return raw generated text."""
    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    ).to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            inputs,
            max_new_tokens=128,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id,
        )

    new_tokens = output_ids[0, inputs.shape[-1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


# ---------------------------------------------------------------------------
# 4. Rollout collector
# ---------------------------------------------------------------------------

def run_episode(difficulty: int) -> list[dict]:
    """
    Run one complete episode; return list of
    {prompt_messages, completion, reward, reward_components} dicts.
    """
    obs      = client.reset(difficulty=difficulty)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    samples  = []

    for _ in range(20):   # hard cap matches env MAX_TURNS
        user_msg = obs_to_user_message(
            obs,
            obs.get("workflow_stage", "START"),
            obs.get("turn_number", 0),
        )
        messages.append({"role": "user", "content": user_msg})

        # Generate & parse
        completion   = generate_action(list(messages))
        action_type, content = parse_action(completion)

        # Step env
        obs = client.step(action_type, content)

        samples.append({
            "messages":          list(messages),
            "completion":        completion,
            "reward":            obs["reward"],
            "reward_components": obs.get("reward_components", {}),
        })

        messages.append({"role": "assistant", "content": completion})

        if obs["done"]:
            break

    return samples


def collect_rollouts(
    n: int,
    difficulty: int,
) -> tuple[list[str], list[str], list[float]]:
    """
    Collect n episode rollouts.
    Returns (prompts, completions, rewards) as flat lists for GRPOTrainer.
    """
    prompts, completions, rewards = [], [], []

    for ep in range(n):
        samples = run_episode(difficulty)
        for s in samples:
            prompt_text = tokenizer.apply_chat_template(
                s["messages"],
                tokenize=False,
                add_generation_prompt=True,
            )
            prompts.append(prompt_text)
            completions.append(s["completion"])
            rewards.append(s["reward"])

        ep_reward = sum(s["reward"] for s in samples)
        print(f"    ep {ep+1}/{n}  steps={len(samples)}  ep_reward={ep_reward:+.3f}")

    return prompts, completions, rewards


# ---------------------------------------------------------------------------
# 5. Reward log helper
# ---------------------------------------------------------------------------

reward_log: list[dict] = []

def log_rewards(step: int, rewards: list[float], difficulty: int) -> None:
    entry = {
        "step": step,
        "difficulty": difficulty,
        "mean_reward": sum(rewards) / len(rewards),
        "max_reward":  max(rewards),
        "min_reward":  min(rewards),
        "n_samples":   len(rewards),
    }
    reward_log.append(entry)
    with open(REWARD_LOG_PATH, "a") as f:
        f.write(json.dumps(entry) + "\n")
    print(
        f"  📊 step={step:4d}  diff={difficulty}  "
        f"mean={entry['mean_reward']:+.3f}  "
        f"max={entry['max_reward']:+.3f}"
    )


# ---------------------------------------------------------------------------
# 6. GRPOTrainer setup
# ---------------------------------------------------------------------------

from datasets import Dataset
from trl import GRPOTrainer, GRPOConfig


def make_reward_fn(precomputed: dict[str, float]):
    """
    GRPOTrainer calls reward_funcs(prompts, completions) → list[float].
    We pre-run rollouts and store results; the reward_fn just looks them up.
    """
    def reward_fn(prompts: list[str], completions: list[str], **kwargs) -> list[float]:
        return [
            precomputed.get(p + c, 0.0)
            for p, c in zip(prompts, completions)
        ]
    return reward_fn


grpo_config = GRPOConfig(
    output_dir=OUTPUT_DIR,
    num_train_epochs=1,                    # we control steps manually
    per_device_train_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRAD_ACCUM,
    learning_rate=LR,
    kl_coeff=KL_COEFF,
    logging_steps=1,
    save_steps=50,
    fp16=not USE_UNSLOTH,
    report_to=REPORT_TO,
    max_completion_length=128,
    remove_unused_columns=False,
)


# ---------------------------------------------------------------------------
# 7. Training loop
# ---------------------------------------------------------------------------

print(f"\n🚀 Starting GRPO training for {NUM_TRAIN_STEPS} steps")
print(f"   Rollouts per step : {ROLLOUTS_PER_STEP}")
print(f"   KL coefficient    : {KL_COEFF}")
print(f"   Difficulty schedule: {DIFFICULTY_SCHEDULE}\n")

for step in range(NUM_TRAIN_STEPS):
    # Determine difficulty for this step
    difficulty = 1
    for threshold, d in sorted(DIFFICULTY_SCHEDULE.items()):
        if step >= threshold:
            difficulty = d

    print(f"\n[Step {step+1}/{NUM_TRAIN_STEPS}]  difficulty={difficulty}")

    # -- Collect rollouts --
    prompts, completions, rewards = collect_rollouts(
        ROLLOUTS_PER_STEP, difficulty
    )
    log_rewards(step + 1, rewards, difficulty)

    # -- Build dataset for this step --
    reward_lookup = {
        p + c: r
        for p, c, r in zip(prompts, completions, rewards)
    }
    step_dataset = Dataset.from_dict({
        "prompt":     prompts,
        "completion": completions,
    })

    # -- GRPOTrainer one-step update --
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=make_reward_fn(reward_lookup),
        args=grpo_config,
        train_dataset=step_dataset,
        processing_class=tokenizer,
    )
    trainer.train()

    # Save checkpoint every 50 steps
    if (step + 1) % 50 == 0:
        ckpt = os.path.join(OUTPUT_DIR, f"step_{step+1}")
        model.save_pretrained(ckpt)
        tokenizer.save_pretrained(ckpt)
        print(f"  💾 Checkpoint saved: {ckpt}")


# ---------------------------------------------------------------------------
# 8. Final save
# ---------------------------------------------------------------------------

model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"\n✅ GRPO training complete.")
print(f"   Model  → {OUTPUT_DIR}")
print(f"   Rewards → {REWARD_LOG_PATH}")
print("\nPlot rewards with:  python training/plot_rewards.py")
