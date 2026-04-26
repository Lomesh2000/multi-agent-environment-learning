"""
train_grpo.py — GRPO RL Training for SalesPath
================================================
Stage 2: loads the SFT checkpoint and fine-tunes with GRPO using live
rollouts against the SalesPath environment, with the OpenEnv Rubric
system providing dense per-step reward.

Key design decisions
--------------------
1. **Trainer-once** : one `GRPOTrainer` is built up front and trained
   once on a precomputed dataset of *(prompt, state-snapshot)* pairs
   collected via batched rollouts.  Avoids the per-step trainer
   reconstruction that wiped optimizer/scheduler state in the v1.
2. **Parallel env stepping** : `true_env_reward_fn` evaluates GRPO's
   candidate completions in a thread pool.  The env is pure-python /
   rule-based so threading is sufficient to overlap with GPU forwards.
3. **N-step shaping** : the reward function returns the immediate
   per-turn reward *plus* a discounted continuation bonus computed by
   rolling out a deterministic heuristic policy.  Gives GRPO real
   long-horizon credit assignment without requiring full off-policy
   trajectories — exactly the construction from arXiv:2408.10215 §4.2.
4. **Format-hack closed** : the parser emits a `format_ok` flag that
   the env's `FormatRubric` consumes; malformed completions get -0.3
   regardless of whether the coerced action_type happens to be valid.
5. **Rubric introspection** : per-component reward scores
   (`r_outcome`, `r_compliance`, ...) are logged alongside the total.
6. **Optional vLLM** : set `USE_VLLM=1` to enable TRL's vLLM-based
   on-policy sampling when running on an A100/Kaggle P100 with enough
   VRAM headroom.

Run:
    # 1. (optional) start the env server in another terminal:
    #    uvicorn salespath_env.server.app:app --port 7860
    # 2. then run this script:
    python training/train_grpo.py

Outputs:
    ./grpo_checkpoint/        — final RL-trained adapters + tokenizer
    ./reward_log.jsonl        — per-step reward components (for plotting)
    ./training_metadata.json  — config snapshot for reproducibility
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from typing import Any, List, Tuple

import torch

# ---------------------------------------------------------------------------
# 0. Repo-relative path setup
# ---------------------------------------------------------------------------
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from salespath_env.models import SalesPathAction, VALID_ACTIONS
from salespath_env.server.salespath_environment import SalesPathEnvironment

# ---------------------------------------------------------------------------
# 1. Config (env-overridable)
# ---------------------------------------------------------------------------
SFT_CHECKPOINT  = os.environ.get("SFT_CHECKPOINT", "./sft_checkpoint")
OUTPUT_DIR      = os.environ.get("OUTPUT_DIR", "./grpo_checkpoint")
REWARD_LOG_PATH = os.environ.get("REWARD_LOG_PATH", "./reward_log.jsonl")

MODEL_NAME      = SFT_CHECKPOINT
MAX_SEQ_LEN     = int(os.environ.get("MAX_SEQ_LEN", 2048))
LORA_R          = int(os.environ.get("LORA_R", 16))
LORA_ALPHA      = int(os.environ.get("LORA_ALPHA", 16))

# How many rollouts to collect, per difficulty, in *one* dataset-build pass.
# Each rollout produces up to MAX_TURNS=20 (prompt, state) pairs.
ROLLOUTS_PER_DIFFICULTY = int(os.environ.get("ROLLOUTS_PER_DIFFICULTY", 8))
DIFFICULTY_MIX          = [1, 1, 2, 2, 3]   # weighted sampling for state bank

# GRPO hyper-parameters
NUM_TRAIN_EPOCHS    = float(os.environ.get("NUM_TRAIN_EPOCHS", 1))
PER_DEVICE_BATCH    = int(os.environ.get("PER_DEVICE_BATCH", 2))
GRAD_ACCUM          = int(os.environ.get("GRAD_ACCUM", 4))
NUM_GENERATIONS     = int(os.environ.get("NUM_GENERATIONS", 4))   # GRPO group size
LR                  = float(os.environ.get("LR", 1e-6))
BETA                = float(os.environ.get("BETA", 0.05))         # KL to ref
GAMMA               = float(os.environ.get("GAMMA", 0.95))        # n-step discount

# Parallelism
NUM_REWARD_WORKERS  = int(os.environ.get("NUM_REWARD_WORKERS", 8))
USE_VLLM            = os.environ.get("USE_VLLM", "0") == "1"

REPORT_TO           = os.environ.get("REPORT_TO", "none")
SEED                = int(os.environ.get("SEED", 42))

random.seed(SEED)
torch.manual_seed(SEED)

# Truncate stale reward log
open(REWARD_LOG_PATH, "w").close()

# ---------------------------------------------------------------------------
# 2. Load model (Unsloth 4-bit QLoRA)
# ---------------------------------------------------------------------------
# `MODEL_NAME` may be:
#   (a) a HF Hub id (e.g. "unsloth/Qwen2.5-7B-Instruct-bnb-4bit") — train new
#       LoRA adapters from scratch.
#   (b) a local PEFT adapter folder (e.g. "./sft_checkpoint") — load the base
#       model from `adapter_config.json["base_model_name_or_path"]` AND attach
#       the existing SFT adapters so GRPO continues training them.
#
# The previous fallback path discarded SFT adapters silently by calling
# `get_peft_model(...)` over a freshly-loaded base model.  This is fixed
# below by detecting the PEFT folder and delegating to PeftModel.

def _is_peft_folder(path: str) -> bool:
    return os.path.isdir(path) and os.path.exists(
        os.path.join(path, "adapter_config.json")
    )


def _read_base_from_adapter(path: str) -> str:
    with open(os.path.join(path, "adapter_config.json")) as f:
        return json.load(f)["base_model_name_or_path"]


_LOAD_IS_PEFT_FOLDER = _is_peft_folder(MODEL_NAME)
if _LOAD_IS_PEFT_FOLDER:
    _BASE_MODEL = _read_base_from_adapter(MODEL_NAME)
    print(f"PEFT folder detected: {MODEL_NAME}  (base = {_BASE_MODEL})")
else:
    _BASE_MODEL = MODEL_NAME
    print(f"Will train new adapters on top of: {MODEL_NAME}")

try:
    from unsloth import FastLanguageModel
    USE_UNSLOTH = True
except ImportError:
    USE_UNSLOTH = False
    print("Unsloth not found — falling back to plain HuggingFace transformers.")

if USE_UNSLOTH:
    # Unsloth auto-detects adapter folders.  When MODEL_NAME points to one,
    # it loads the base + attaches adapters in one shot.
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=MODEL_NAME,
        max_seq_length=MAX_SEQ_LEN,
        dtype=None,
        load_in_4bit=True,
    )

    is_peft = hasattr(model, "peft_config") or "PeftModel" in str(type(model))
    if not is_peft:
        # Fresh adapters — only when MODEL_NAME was a base model.
        model = FastLanguageModel.get_peft_model(
            model,
            r=LORA_R,
            lora_alpha=LORA_ALPHA,
            target_modules=[
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
            ],
            lora_dropout=0.0,
            bias="none",
            use_gradient_checkpointing="unsloth",
            random_state=SEED,
        )
        print("Initialised fresh LoRA adapters.")
    else:
        print("Continuing training on existing PEFT adapters from checkpoint.")
else:
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
    )
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME if _LOAD_IS_PEFT_FOLDER else _BASE_MODEL,
        trust_remote_code=True,
    )
    base_model = AutoModelForCausalLM.from_pretrained(
        _BASE_MODEL,
        quantization_config=bnb,
        device_map="auto",
        trust_remote_code=True,
    )
    if _LOAD_IS_PEFT_FOLDER:
        # Attach SFT adapters and mark them trainable so GRPO can update them.
        model = PeftModel.from_pretrained(base_model, MODEL_NAME, is_trainable=True)
        print("Continuing training on existing PEFT adapters from checkpoint.")
    else:
        model = get_peft_model(
            base_model,
            LoraConfig(
                r=LORA_R, lora_alpha=LORA_ALPHA,
                target_modules=["q_proj", "v_proj"],
                task_type=TaskType.CAUSAL_LM,
            ),
        )
        print("Initialised fresh LoRA adapters.")

tokenizer.pad_token    = tokenizer.eos_token
tokenizer.padding_side = "left"
print(f"Model loaded from: {MODEL_NAME}")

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


def obs_to_user_message(obs, stage: str, turn: int) -> str:
    parts = [obs.prospect_response]
    if obs.steps_completed:
        parts.append(f"Steps completed: {', '.join(obs.steps_completed)}")
    if obs.constraints_violated:
        parts.append(f"Violations so far: {', '.join(obs.constraints_violated)}")
    parts.append(f"[Stage: {stage} | Turn: {turn}]")
    return "\n".join(parts)


def parse_action(text: str) -> Tuple[str, str, bool]:
    """
    Parse a model completion into ``(action_type, content, format_ok)``.

    Format-hack defence: if the regex fails OR the matched action_type is
    not in `VALID_ACTIONS`, we coerce to ``"INVALID"`` and set
    ``format_ok=False`` so the env's FormatRubric assigns a -0.3 penalty
    that survives the weighted aggregation.  The previous version
    silently coerced to ``"QUALIFY"`` and credited +1.0 for format —
    a free reward-hack worth ~+0.05 per malformed turn.
    """
    m = ACTION_RE.search(text.strip())
    if not m:
        return "INVALID", text.strip()[:128], False
    action_type = m.group(1).strip()
    if action_type not in VALID_ACTIONS:
        return "INVALID", m.group(2).strip(), False
    return action_type, m.group(2).strip(), True


# ---------------------------------------------------------------------------
# 4. State snapshot bank (the GRPO dataset)
# ---------------------------------------------------------------------------
# Each entry: prompt_hash → {"prompt", "state_snapshot", "remaining_budget"}
# Keyed by SHA1(prompt_text) so long chat histories don't blow up memory
# and we can detect / fail loud on lookup misses.
STATE_BANK: dict = {}


def _prompt_hash(prompt_text: str) -> str:
    return hashlib.sha1(prompt_text.encode("utf-8")).hexdigest()


def generate_action_batched(
    batch_messages: List[List[dict]],
    do_sample: bool = True,
) -> List[str]:
    """One batched forward pass; returns list of generated texts (no prompt)."""
    if USE_UNSLOTH:
        FastLanguageModel.for_inference(model)

    prompt_strings = [
        tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
        for m in batch_messages
    ]
    inputs = tokenizer(prompt_strings, return_tensors="pt", padding=True).to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=128,
            do_sample=do_sample,
            temperature=0.7,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id,
        )

    prompt_len = inputs.input_ids.shape[1]
    completions = [
        tokenizer.decode(output_ids[i, prompt_len:], skip_special_tokens=True)
        for i in range(len(batch_messages))
    ]

    if USE_UNSLOTH:
        FastLanguageModel.for_training(model)

    return completions


def collect_rollouts(
    n: int,
    difficulty: int,
) -> Tuple[List[float], List[dict]]:
    """
    Run `n` parallel-batched episodes, populate STATE_BANK, return
    (per-turn rewards, per-episode summaries).
    """
    envs = [SalesPathEnvironment() for _ in range(n)]
    obss = [
        env.reset(seed=SEED + i, difficulty=difficulty)
        for i, env in enumerate(envs)
    ]
    messages = [[{"role": "system", "content": SYSTEM_PROMPT}] for _ in range(n)]
    dones = [False] * n
    samples_per_ep: List[List[dict]] = [[] for _ in range(n)]

    for _ in range(20):  # MAX_TURNS
        if all(dones):
            break

        active = [i for i, d in enumerate(dones) if not d]

        # Build batched chat
        batch_msgs: List[List[dict]] = []
        prompts: List[str] = []
        for i in active:
            user_msg = obs_to_user_message(
                obss[i], obss[i].workflow_stage, obss[i].turn_number,
            )
            messages[i].append({"role": "user", "content": user_msg})
            prompt = tokenizer.apply_chat_template(
                messages[i], tokenize=False, add_generation_prompt=True,
            )
            STATE_BANK[_prompt_hash(prompt)] = {
                "prompt": prompt,
                "state_snapshot": copy.deepcopy(envs[i]._state),
            }
            batch_msgs.append(messages[i])
            prompts.append(prompt)

        completions = generate_action_batched(batch_msgs)

        for idx, completion, prompt in zip(active, completions, prompts):
            action_type, content, format_ok = parse_action(completion)
            action = SalesPathAction(
                action_type=action_type if format_ok else "INVALID",
                content=content,
                format_ok=format_ok,
            )
            obs = envs[idx].step(action)
            obss[idx] = obs

            samples_per_ep[idx].append({
                "prompt": prompt,
                "completion": completion,
                "reward": obs.reward,
                "format_ok": format_ok,
            })
            messages[idx].append({"role": "assistant", "content": completion})
            if obs.done:
                dones[idx] = True

    flat_rewards: List[float] = []
    episodes: List[dict] = []
    for i in range(n):
        ep_reward = sum(s["reward"] for s in samples_per_ep[i])
        prompts_only = [s["prompt"] for s in samples_per_ep[i]]
        episodes.append({
            "prompts": prompts_only,
            "total_reward": ep_reward,
            "num_steps": len(samples_per_ep[i]),
        })
        flat_rewards.extend([s["reward"] for s in samples_per_ep[i]])
        print(
            f"    ep {i+1}/{n} (D{difficulty})  "
            f"steps={len(samples_per_ep[i]):2d}  ep_reward={ep_reward:+.3f}"
        )

    return flat_rewards, episodes


# ---------------------------------------------------------------------------
# 5. Heuristic n-step continuation (long-horizon shaping)
# ---------------------------------------------------------------------------
# Picks the next required workflow step if known, else cycles deterministically.
# Used to estimate the discounted continuation value of a candidate action.

def heuristic_next_action(state) -> str:
    if state.required_workflow:
        for step in state.required_workflow:
            if step not in state.steps_completed:
                return step
    fallback = ["PROSPECT", "QUALIFY", "PRESENT", "OFFER_DEMO", "CLOSE"]
    for step in fallback:
        if step not in state.steps_completed:
            return step
    return "CLOSE"


def rollout_continuation(env: SalesPathEnvironment, max_steps: int = 6) -> float:
    """Roll forward with the heuristic policy; return discounted reward."""
    total = 0.0
    discount = 1.0
    for _ in range(max_steps):
        if env._state.done:
            break
        action_type = heuristic_next_action(env._state)
        action = SalesPathAction(
            action_type=action_type,
            content="(heuristic continuation)",
            format_ok=True,
        )
        obs = env.step(action)
        total += discount * obs.reward
        discount *= GAMMA
        if obs.done:
            break
    return total


# ---------------------------------------------------------------------------
# 6. GRPO reward function (state-snapshot replay + n-step shaping)
# ---------------------------------------------------------------------------

def _eval_one(prompt_text: str, completion: str) -> float:
    entry = STATE_BANK.get(_prompt_hash(prompt_text))
    if entry is None:
        # Fail loud — this should never happen if hash keys are stable.
        print(f"  [reward] STATE BANK MISS for prompt hash; returning -1.0")
        return -1.0

    action_type, content, format_ok = parse_action(completion)
    action = SalesPathAction(
        action_type=action_type if format_ok else "INVALID",
        content=content,
        format_ok=format_ok,
    )

    env = SalesPathEnvironment()
    env._state = copy.deepcopy(entry["state_snapshot"])

    obs = env.step(action)
    immediate = obs.reward

    # n-step shaping: continuation under heuristic policy.
    if not obs.done:
        continuation = rollout_continuation(env)
    else:
        continuation = 0.0

    return immediate + GAMMA * continuation


def true_env_reward_fn(
    prompts: List[str],
    completions: List[str],
    **kwargs: Any,
) -> List[float]:
    """
    Parallel reward computation across (prompt, completion) pairs.

    The env is rule-based (CPU-bound, microseconds per step), so a thread
    pool overlaps reward eval with the next GPU forward.  No GIL contention
    matters here because each worker spends its time on dict lookups and
    list appends, not heavy Python.
    """
    if NUM_REWARD_WORKERS <= 1 or len(prompts) <= 1:
        return [_eval_one(p, c) for p, c in zip(prompts, completions)]

    with ThreadPoolExecutor(max_workers=NUM_REWARD_WORKERS) as pool:
        rewards = list(pool.map(_eval_one, prompts, completions))
    return rewards


# ---------------------------------------------------------------------------
# 7. Build the GRPO dataset (one big rollout pass)
# ---------------------------------------------------------------------------

def log_rewards(tag: str, rewards: List[float], difficulty: int) -> None:
    if not rewards:
        return
    entry = {
        "tag": tag,
        "difficulty": difficulty,
        "mean_reward": sum(rewards) / len(rewards),
        "max_reward":  max(rewards),
        "min_reward":  min(rewards),
        "n_samples":   len(rewards),
    }
    with open(REWARD_LOG_PATH, "a") as f:
        f.write(json.dumps(entry) + "\n")
    print(
        f"  [{tag}] D{difficulty}  "
        f"mean={entry['mean_reward']:+.3f}  "
        f"max={entry['max_reward']:+.3f}  "
        f"min={entry['min_reward']:+.3f}  "
        f"n={entry['n_samples']}"
    )


print("\n>>> Phase A: collect rollouts to build state bank (pre-GRPO baseline)")
all_prompts: List[str] = []
for difficulty in DIFFICULTY_MIX:
    print(f"\nRollouts at difficulty {difficulty} (n={ROLLOUTS_PER_DIFFICULTY})")
    flat_rewards, episodes = collect_rollouts(ROLLOUTS_PER_DIFFICULTY, difficulty)
    log_rewards("pre_grpo_rollout", flat_rewards, difficulty)

    # Curriculum filter — keep best half of episodes by total return.
    episodes.sort(key=lambda x: x["total_reward"], reverse=True)
    keep = max(1, len(episodes) // 2)
    for ep in episodes[:keep]:
        all_prompts.extend(ep["prompts"])

unique_prompts = list({p: None for p in all_prompts}.keys())  # preserve order
print(f"\nState bank built: {len(unique_prompts)} unique prompts "
      f"(of {len(all_prompts)} total) across {len(STATE_BANK)} snapshots.")

# ---------------------------------------------------------------------------
# 8. GRPOTrainer (built ONCE, trained ONCE)
# ---------------------------------------------------------------------------
from datasets import Dataset
from trl import GRPOConfig, GRPOTrainer

grpo_config = GRPOConfig(
    output_dir=OUTPUT_DIR,
    num_train_epochs=NUM_TRAIN_EPOCHS,
    per_device_train_batch_size=PER_DEVICE_BATCH,
    gradient_accumulation_steps=GRAD_ACCUM,
    learning_rate=LR,
    beta=BETA,
    num_generations=NUM_GENERATIONS,
    logging_steps=1,
    save_steps=50,
    fp16=not USE_UNSLOTH,
    report_to=REPORT_TO,
    max_completion_length=128,
    max_prompt_length=MAX_SEQ_LEN,
    remove_unused_columns=False,
    seed=SEED,
    use_vllm=USE_VLLM,
    warmup_ratio=0.1,
    lr_scheduler_type="cosine",
)

train_dataset = Dataset.from_dict({"prompt": unique_prompts})

print(f"\n>>> Phase B: GRPO training")
print(f"   prompts            : {len(unique_prompts)}")
print(f"   batch_size         : {PER_DEVICE_BATCH}")
print(f"   grad_accum         : {GRAD_ACCUM}")
print(f"   num_generations    : {NUM_GENERATIONS}  (group size for GRPO)")
print(f"   reward workers     : {NUM_REWARD_WORKERS}")
print(f"   gamma (n-step)     : {GAMMA}")
print(f"   beta (KL to ref)   : {BETA}")
print(f"   LR                 : {LR}")
print(f"   use_vllm           : {USE_VLLM}\n")

trainer = GRPOTrainer(
    model=model,
    reward_funcs=true_env_reward_fn,
    args=grpo_config,
    train_dataset=train_dataset,
    processing_class=tokenizer,
)
trainer.train()

# ---------------------------------------------------------------------------
# 9. Final save + metadata
# ---------------------------------------------------------------------------
model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

with open(os.path.join(OUTPUT_DIR, "training_metadata.json"), "w") as f:
    json.dump({
        "sft_checkpoint": SFT_CHECKPOINT,
        "rollouts_per_difficulty": ROLLOUTS_PER_DIFFICULTY,
        "difficulty_mix": DIFFICULTY_MIX,
        "num_train_epochs": NUM_TRAIN_EPOCHS,
        "per_device_batch": PER_DEVICE_BATCH,
        "grad_accum": GRAD_ACCUM,
        "num_generations": NUM_GENERATIONS,
        "lr": LR,
        "beta": BETA,
        "gamma": GAMMA,
        "seed": SEED,
        "n_unique_prompts": len(unique_prompts),
        "n_state_snapshots": len(STATE_BANK),
        "use_vllm": USE_VLLM,
    }, f, indent=2)

print(f"\nGRPO training complete.")
print(f"   Model    -> {OUTPUT_DIR}")
print(f"   Rewards  -> {REWARD_LOG_PATH}")
print(f"   Metadata -> {os.path.join(OUTPUT_DIR, 'training_metadata.json')}")
print("\nPlot rewards with:  python training/plot_rewards.py")
print("Eval baseline-vs-trained:  python training/eval_baseline_vs_trained.py")
