---
title: SalesPath Environment
emoji: 🤝
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: RL gym environment for training B2B sales agents via GRPO
---

# SalesPath — RL Environment for B2B Sales Agents

A [OpenEnv](https://github.com/openenv)-compatible reinforcement learning gym
that trains an LLM to navigate the full B2B sales process through GRPO.

The agent must learn to qualify leads, handle objections, offer demos,
negotiate, and close — all while respecting business rules enforced by a
deterministic rule-based ProspectSimulator (no LLM on the environment side).

---

## Quick Start (hosted on HF Spaces)

### Reset
```bash
curl -X POST https://lomesh7777-openenv-multi-agent-rl.hf.space/reset \
  -H "Content-Type: application/json" \
  -d '{"difficulty": 1}'
```

### Step
```bash
curl -X POST https://lomesh7777-openenv-multi-agent-rl.hf.space/step \
  -H "Content-Type: application/json" \
  -d '{
    "action": {
      "action_type": "PROSPECT",
      "content": "Hello! I understand you have inventory tracking challenges. Tell me more."
    }
  }'
```

### Health check
```bash
curl https://lomesh7777-openenv-multi-agent-rl.hf.space/health
```

---

## Action Space

| Action | When to use |
|---|---|
| `PROSPECT` | Opening turn only — initial outreach |
| `QUALIFY` | Uncover budget, decision maker, pain points |
| `PRESENT` | Pitch the solution (requires QUALIFY first) |
| `HANDLE_OBJECTION` | Respond to pricing / timing objections |
| `OFFER_DEMO` | Schedule a live product demo |
| `NEGOTIATE` | Discuss pricing/terms (requires OFFER_DEMO + known budget) |
| `CLOSE` | Attempt to sign the deal |
| `FOLLOW_UP` | Re-engage after prospect silence |
| `DISQUALIFY` | End the conversation (correct only if budget < threshold AND no decision maker) |

---

## Business Rules Enforced

| Rule | Description |
|---|---|
| R01 | Must QUALIFY before PRESENT |
| R02 | Must OFFER_DEMO before NEGOTIATE |
| R03 | Cannot NEGOTIATE while budget is unknown |
| R04 | Discount in NEGOTIATE only after 2 objections handled |
| R05 | Cannot repeat the same action on consecutive turns |
| R06 | First action must be PROSPECT |
| R07 | FOLLOW_UP only valid after prospect silence (no response for 1+ turns) |
| R08 | DISQUALIFY valid only when budget < threshold AND no decision maker |
| R09 | Must OFFER_DEMO before CLOSE (difficulty 2+) |

---

## Reward Function

Composite weighted reward computed every step:

| Component | Weight | Description |
|---|---|---|
| `r_outcome` | 0.40 | +1.0 on successful close, +0.5 on valid DISQUALIFY, -0.5 on bad close |
| `r_compliance` | 0.30 | -0.2 per rule violation this turn |
| `r_ordering` | 0.15 | Fraction of workflow steps completed in correct order |
| `r_efficiency` | 0.10 | Penalty for turns beyond the optimal episode length |
| `r_format` | 0.05 | +1.0 for valid action type, -0.1 for invalid |

---

## Difficulty Levels

| Level | Description | Correct terminal action |
|---|---|---|
| 1 | Budget known, decision maker present, easy close | CLOSE |
| 2 | Budget hidden, 1 objection, demo required | CLOSE |
| 3 | Budget hidden, 2 objections, stalling prospect | CLOSE |
| 4 | Misleading signals, low budget, no decision maker | DISQUALIFY |

---

## Training Pipeline

```
sft_demos.jsonl (14 expert demos)
        ↓
   train_sft.py   ← SFT warm-start (SFTTrainer, TRL)
        ↓
  sft_checkpoint/
        ↓
  train_grpo.py  ← GRPO RL fine-tuning (GRPOTrainer, TRL + Unsloth 4-bit)
        ↓
 grpo_checkpoint/ + reward_log.jsonl
        ↓
 plot_rewards.py  ← reward curves
```

### Commands

```bash
# 1. Smoke test (no GPU, ~30 seconds)
python training/train_test.py

# 2. SFT warm-start (~15 min on T4)
python training/train_sft.py

# 3. Full GRPO training (~60 min on T4)
uvicorn salespath_env.server.app:app --port 7860 &
python training/train_grpo.py

# 4. Plot reward curves
python training/plot_rewards.py
```

---

## File Structure

```
salespath-env/
├── salespath_env/
│   ├── client.py                  ← HTTP client for training scripts
│   ├── models.py                  ← SalesPathAction / Observation / State
│   └── server/
│       ├── app.py                 ← FastAPI app (OpenEnv)
│       ├── salespath_environment.py
│       ├── prospect_simulator.py  ← Rule-based, no LLM
│       ├── rules.py               ← 9 business rules (R01–R09)
│       ├── reward.py              ← 5-component reward function
│       └── task_bank.py           ← Prospect profiles (4 difficulty levels)
├── training/
│   ├── sft_demos.jsonl            ← Expert demonstration data
│   ├── train_test.py              ← Smoke test (no GPU)
│   ├── train_sft.py               ← SFT warm-start
│   ├── train_grpo.py              ← GRPO RL training
│   └── plot_rewards.py            ← Reward curve visualisation
├── Dockerfile
└── requirements.txt
```

---

## Links

- 📝 Blog post: _[add HuggingFace blog link here]_
- 🎥 Demo video: _[add YouTube link here]_
- 🤗 HF Space: https://huggingface.co/spaces/Lomesh7777/openenv-multi-agent-RL
