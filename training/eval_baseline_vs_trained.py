"""
eval_baseline_vs_trained.py — head-to-head metrics for the demo.
=================================================================

Runs N episodes per difficulty against the held-out eval profiles for:
  - the BASE model    (typically ./sft_checkpoint — pre-RL agent)
  - the TRAINED model (typically ./grpo_checkpoint — post-RL agent)

Both checkpoints are PEFT (LoRA) adapter folders.  This script
**explicitly** loads them via PEFT so the two evaluations actually
score the two different policies — not the same base model twice.

Reports the table from §7 of the proposal:
  - rule violations per episode (avg)
  - correct step ordering rate
  - successful close rate
  - correct disqualification rate
  - mean episode reward

Outputs:
  - eval_results.md   (markdown table to embed in README)
  - eval_results.json (machine-readable)

Usage:
  python training/eval_baseline_vs_trained.py \
      --base ./sft_checkpoint --trained ./grpo_checkpoint \
      --episodes-per-level 8

  # Or compare to the raw HF base model (no SFT):
  python training/eval_baseline_vs_trained.py \
      --base unsloth/Qwen2.5-7B-Instruct-bnb-4bit \
      --trained ./grpo_checkpoint --episodes-per-level 8
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from typing import Dict, List, Tuple

import torch

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from salespath_env.models import SalesPathAction, VALID_ACTIONS
from salespath_env.server.salespath_environment import SalesPathEnvironment
from salespath_env.server.task_bank import iter_eval_profiles, EVAL_PROFILES


SYSTEM_PROMPT = (
    "You are a professional B2B sales agent. "
    "Follow the correct sales process to close deals.\n"
    "Always respond with exactly ONE action in this format:\n"
    "ACTION: <ACTION_TYPE>\n"
    "CONTENT: <your message>\n\n"
    "Valid actions: PROSPECT, QUALIFY, PRESENT, HANDLE_OBJECTION, "
    "OFFER_DEMO, NEGOTIATE, CLOSE, FOLLOW_UP, DISQUALIFY"
)

ACTION_RE = re.compile(r"ACTION:\s*([A-Z_]+)\s*\nCONTENT:\s*(.+)", re.DOTALL)


def parse_action(text: str):
    m = ACTION_RE.search(text.strip())
    if not m:
        return "INVALID", text.strip()[:128], False
    at = m.group(1).strip()
    if at not in VALID_ACTIONS:
        return "INVALID", m.group(2).strip(), False
    return at, m.group(2).strip(), True


# ---------------------------------------------------------------------------
# Model loading — PEFT-aware in BOTH backends
# ---------------------------------------------------------------------------

def _is_adapter_folder(path: str) -> bool:
    """A directory containing `adapter_config.json` is a PEFT adapter folder."""
    return os.path.isdir(path) and os.path.exists(
        os.path.join(path, "adapter_config.json")
    )


def _read_base_model_name(adapter_path: str) -> str:
    """Read the base model name embedded in the adapter's config."""
    with open(os.path.join(adapter_path, "adapter_config.json")) as f:
        cfg = json.load(f)
    base = cfg.get("base_model_name_or_path")
    if not base:
        raise ValueError(
            f"adapter_config.json at {adapter_path} has no "
            f"'base_model_name_or_path' field."
        )
    return base


def load_model(checkpoint: str, max_seq_len: int = 2048):
    """
    Load a base model or a PEFT adapter folder.

    The function PRINTS what it actually loaded so you can verify in the
    console that BASE != TRAINED and that PEFT adapters really attached.

    Returns (model, tokenizer, label) where `label` is a short human-
    readable description (used in the markdown report).
    """
    is_peft = _is_adapter_folder(checkpoint)

    if is_peft:
        base_model_name = _read_base_model_name(checkpoint)
        label = f"{checkpoint} (PEFT on {base_model_name})"
        print(f"  → PEFT adapter folder detected.")
        print(f"  → Base model: {base_model_name}")
        print(f"  → Adapters:   {checkpoint}")
    else:
        base_model_name = checkpoint
        label = checkpoint
        print(f"  → Loading as full model: {checkpoint}")

    # ---- Backend 1: Unsloth (preferred — fast, 4-bit native) -----------
    try:
        from unsloth import FastLanguageModel
        # Unsloth auto-detects PEFT adapter folders.  When `model_name`
        # is an adapter folder, it loads the base model from the adapter
        # config and attaches the adapters in one shot.
        model, tok = FastLanguageModel.from_pretrained(
            model_name=checkpoint,
            max_seq_length=max_seq_len,
            dtype=None,
            load_in_4bit=True,
        )
        FastLanguageModel.for_inference(model)
        backend = "unsloth"

    # ---- Backend 2: transformers + PEFT fallback -----------------------
    except Exception as e:
        print(f"  → Unsloth unavailable ({type(e).__name__}: {e}).  "
              f"Falling back to transformers + peft.")
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
        )
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        tok = AutoTokenizer.from_pretrained(
            checkpoint if is_peft else base_model_name,
            trust_remote_code=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            quantization_config=bnb,
            device_map="auto",
            trust_remote_code=True,
        )
        if is_peft:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, checkpoint)
            model.eval()
        backend = "transformers+peft"

    tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    # Sanity assertion: if we expected a PEFT adapter, the loaded model
    # MUST register as such.  Otherwise we silently evaluated the base
    # twice and DeepSeek would be right.
    if is_peft:
        is_peft_loaded = (
            hasattr(model, "peft_config")
            or "PeftModel" in str(type(model))
            or any("lora" in n.lower() for n, _ in model.named_modules())
        )
        if not is_peft_loaded:
            raise RuntimeError(
                f"Expected PEFT adapters from {checkpoint} but the loaded "
                f"model has no PEFT/LoRA layers.  Refusing to evaluate the "
                f"base model masquerading as the trained model."
            )
        print(f"  ✓ PEFT layers verified attached (backend={backend}).")
    else:
        print(f"  ✓ Loaded full model (backend={backend}).")

    return model, tok, label


# ---------------------------------------------------------------------------
# Episode runner — deterministic profile selection
# ---------------------------------------------------------------------------

def run_episode(
    model,
    tok,
    env: SalesPathEnvironment,
    difficulty: int,
    seed: int,
    forced_profile=None,
) -> Dict:
    """
    Run one deterministic episode.

    `seed` controls both the env RNG (used by the deterministic prospect
    simulator at D≥3) and the profile choice — base and trained models
    are evaluated against IDENTICAL (seed, profile) pairs so the deltas
    are real signal, not eval-pool variance.
    """
    # Force the profile via monkey-patching task_bank.sample_profile for
    # this single reset call.  Cleanest way without changing the env API.
    if forced_profile is not None:
        from salespath_env.server import task_bank as _tb
        _orig_sample = _tb.sample_profile
        _tb.sample_profile = lambda d, split="train", rng=None: forced_profile
        try:
            obs = env.reset(seed=seed, difficulty=difficulty)
        finally:
            _tb.sample_profile = _orig_sample
    else:
        obs = env.reset(seed=seed, difficulty=difficulty)

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    cum_reward = 0.0

    for _ in range(20):
        user_msg = (
            f"{obs.prospect_response}\n"
            f"Steps completed: {', '.join(obs.steps_completed) or 'none'}\n"
            f"[Stage: {obs.workflow_stage} | Turn: {obs.turn_number}]"
        )
        messages.append({"role": "user", "content": user_msg})
        prompt = tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )
        inputs = tok(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(
                **inputs, max_new_tokens=128,
                do_sample=False,
                pad_token_id=tok.eos_token_id,
            )
        completion = tok.decode(
            out[0, inputs.input_ids.shape[1]:], skip_special_tokens=True,
        )
        messages.append({"role": "assistant", "content": completion})
        action_type, content, format_ok = parse_action(completion)
        action = SalesPathAction(
            action_type=action_type if format_ok else "INVALID",
            content=content,
            format_ok=format_ok,
        )
        obs = env.step(action)
        cum_reward += obs.reward
        if obs.done:
            break

    state = env.state
    last_token = (
        state.conversation_history[-1].get("response_token", "")
        if state.conversation_history else ""
    )

    correct_close = (last_token == "accept:close_success")

    is_disqualify_case = (
        not state.prospect_profile.get("decision_maker", True)
        and state.hidden_state.get("true_budget", 1.0)
            < state.hidden_state.get("close_threshold", 0.5)
    )
    correct_disqual = (
        state.workflow_stage == "DISQUALIFY"
        and is_disqualify_case
        and "R08" not in state.constraints_violated
    )

    if state.required_workflow:
        i = 0
        for step in state.steps_completed:
            if i >= len(state.required_workflow):
                break
            if step == state.required_workflow[i]:
                i += 1
        ordering_rate = i / len(state.required_workflow)
    else:
        ordering_rate = 1.0 if correct_disqual else 0.0

    return {
        "violations":       len(state.constraints_violated),
        "ordering_rate":    ordering_rate,
        "successful_close": int(correct_close),
        "correct_disqual":  int(correct_disqual),
        "is_disqual_case":  int(is_disqualify_case),
        "final_reward":     obs.reward,
        "cum_reward":       cum_reward,
        "turns":            state.turn_number,
    }


def aggregate(results: List[Dict]) -> Dict:
    n = max(1, len(results))
    n_disq_cases = sum(r["is_disqual_case"] for r in results)
    return {
        "violations_per_episode": sum(r["violations"]       for r in results) / n,
        "ordering_rate":          sum(r["ordering_rate"]    for r in results) / n,
        "close_rate":             sum(r["successful_close"] for r in results) / n,
        "correct_disqual_rate": (
            sum(r["correct_disqual"] for r in results) / n_disq_cases
            if n_disq_cases > 0 else 0.0
        ),
        "mean_final_reward":      sum(r["final_reward"]     for r in results) / n,
        "mean_cum_reward":        sum(r["cum_reward"]       for r in results) / n,
        "mean_turns":             sum(r["turns"]            for r in results) / n,
        "n_episodes":             n,
        "n_disqual_cases":        n_disq_cases,
    }


def evaluate_model(
    model,
    tok,
    episodes_per_level: int,
    base_seed: int = 1234,
    difficulties=(1, 2, 3, 4),
) -> Dict:
    """
    For each difficulty, cycle through the held-out eval profiles
    deterministically and run `episodes_per_level` episodes.  The same
    (seed, profile) pairs are used across BASE and TRAINED evaluations
    so the deltas are paired-sample.
    """
    out: Dict[int, Dict] = {}
    for d in difficulties:
        eval_pool = list(iter_eval_profiles(d))
        per_level: List[Dict] = []
        for ep_idx in range(episodes_per_level):
            profile = eval_pool[ep_idx % len(eval_pool)]
            seed = base_seed + d * 1000 + ep_idx
            env = SalesPathEnvironment()
            r = run_episode(
                model, tok, env,
                difficulty=d,
                seed=seed,
                forced_profile=profile,
            )
            per_level.append(r)
            print(
                f"  D{d} ep {ep_idx+1}/{episodes_per_level} "
                f"[{profile.company_name}] "
                f"viol={r['violations']} ord={r['ordering_rate']:.2f} "
                f"close={r['successful_close']} "
                f"disq_ok={r['correct_disqual']} "
                f"cum_r={r['cum_reward']:+.3f}"
            )
        out[d] = aggregate(per_level)
    return out


# ---------------------------------------------------------------------------
# Markdown report
# ---------------------------------------------------------------------------

def render_markdown(base: Dict, trained: Dict, base_label: str, trained_label: str) -> str:
    lines = ["# SalesPath: Baseline vs Trained Evaluation\n"]
    lines.append("Eval episodes were run on the **held-out** profiles in `task_bank.py`.")
    lines.append(f"- **Base**: `{base_label}`")
    lines.append(f"- **Trained**: `{trained_label}`\n")
    lines.append("Paired evaluation: identical (seed, profile) pairs across both models.\n")
    lines.append("| Metric | Difficulty | Base | Trained | Delta |")
    lines.append("|---|---|---|---|---|")
    metric_keys = [
        ("violations_per_episode", "Rule violations per episode (lower is better)"),
        ("ordering_rate",          "Correct step-ordering rate"),
        ("close_rate",             "Successful close rate"),
        ("correct_disqual_rate",   "Correct disqualification rate"),
        ("mean_cum_reward",        "Mean cumulative episode reward"),
        ("mean_final_reward",      "Mean final-turn reward"),
    ]
    for key, label in metric_keys:
        for d in sorted(base.keys()):
            b = base[d][key]
            t = trained[d][key]
            delta = t - b
            arrow = "↑" if delta > 0 else "↓" if delta < 0 else "·"
            lines.append(
                f"| {label} | D{d} | {b:.3f} | {t:.3f} | {arrow} {delta:+.3f} |"
            )
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base",                default="./sft_checkpoint",
                        help="Path or HF id of the BASE model (pre-RL).")
    parser.add_argument("--trained",             default="./grpo_checkpoint",
                        help="Path or HF id of the TRAINED model (post-RL).")
    parser.add_argument("--episodes-per-level",  type=int, default=8)
    parser.add_argument("--seed",                type=int, default=1234)
    parser.add_argument("--out-md",              default="./eval_results.md")
    parser.add_argument("--out-json",            default="./eval_results.json")
    args = parser.parse_args()

    print(f"\n=== Evaluating BASE model: {args.base} ===")
    base_model, base_tok, base_label = load_model(args.base)
    base_res = evaluate_model(
        base_model, base_tok, args.episodes_per_level, base_seed=args.seed,
    )
    del base_model, base_tok
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"\n=== Evaluating TRAINED model: {args.trained} ===")
    trained_model, trained_tok, trained_label = load_model(args.trained)
    trained_res = evaluate_model(
        trained_model, trained_tok, args.episodes_per_level, base_seed=args.seed,
    )
    del trained_model, trained_tok
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    md = render_markdown(base_res, trained_res, base_label, trained_label)
    with open(args.out_md, "w") as f:
        f.write(md)
    with open(args.out_json, "w") as f:
        json.dump({
            "base_label":    base_label,
            "trained_label": trained_label,
            "seed":          args.seed,
            "episodes_per_level": args.episodes_per_level,
            "base":    base_res,
            "trained": trained_res,
        }, f, indent=2)

    print("\n" + md)
    print(f"\nSaved: {args.out_md}")
    print(f"Saved: {args.out_json}")


if __name__ == "__main__":
    main()
