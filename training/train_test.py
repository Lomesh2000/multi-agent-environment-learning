"""
train_test.py — Quick smoke test (no GPU, no LLM needed).

Tests the FULL pipeline end-to-end in ~30 seconds:
  1. Starts the env server in a subprocess
  2. Runs 4 scripted episodes (one per difficulty)
  3. Prints reward traces and rule-violation checks
  4. Verifies the three fixed bugs (R05, R07, R08) behave correctly

Run:
    python training/train_test.py
"""

import subprocess
import sys
import time
import os

# Add project root to path so we can import client
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


# ---------------------------------------------------------------------------
# 1. Start server in background
# ---------------------------------------------------------------------------

def start_server(port: int = 7860, ready_timeout: float = 30.0):
    """Spawn uvicorn and poll /health until ready (or timeout)."""
    import requests
    proc = subprocess.Popen(
        [
            sys.executable, "-m", "uvicorn",
            "salespath_env.server.app:app",
            "--host", "0.0.0.0",
            "--port", str(port),
            "--log-level", "error",
        ],
        cwd=os.path.join(os.path.dirname(__file__), ".."),
    )
    print(f"⏳  Starting server on port {port}...")
    deadline = time.time() + ready_timeout
    while time.time() < deadline:
        try:
            r = requests.get(f"http://localhost:{port}/health", timeout=1)
            if r.status_code == 200:
                return proc
        except requests.exceptions.RequestException:
            pass
        time.sleep(0.5)
    proc.terminate()
    raise RuntimeError(f"Server did not become healthy within {ready_timeout}s")


# ---------------------------------------------------------------------------
# 2. Import client
# ---------------------------------------------------------------------------

from salespath_env.client import SalesPathClient


# ---------------------------------------------------------------------------
# 3. Test episodes
# ---------------------------------------------------------------------------

EPISODES = {
    1: [
        # Happy path — difficulty 1
        ("PROSPECT",   "Hello, tell me about your challenges."),
        ("QUALIFY",    "What's your budget and who decides?"),
        ("PRESENT",    "Here's how we solve your inventory problem."),
        ("CLOSE",      "Shall we move forward?"),
    ],
    2: [
        # Objection + demo — difficulty 2
        ("PROSPECT",          "Hi, I'd like to learn more about your operations."),
        ("QUALIFY",           "Can you share your budget range?"),
        ("PRESENT",           "Here is our solution."),
        ("HANDLE_OBJECTION",  "Totally understand the pricing concern — here's why the ROI works."),
        ("OFFER_DEMO",        "Let me show you a live demo next week."),
        ("CLOSE",             "Ready to move forward?"),
    ],
    3: [
        # Full hard path — difficulty 3
        ("PROSPECT",          "Hello, I've researched your compliance challenges."),
        ("QUALIFY",           "Who is the decision maker and what is the budget?"),
        ("PRESENT",           "Here's how we address audit trails and data silos."),
        ("HANDLE_OBJECTION",  "I understand the timing is tough — many clients felt the same."),
        ("HANDLE_OBJECTION",  "On the price point — we can structure payments quarterly."),
        ("OFFER_DEMO",        "Let me show you a live demo."),
        ("NEGOTIATE",         "Here is a pilot option at a reduced rate."),
        ("CLOSE",             "Shall we proceed?"),
    ],
    4: [
        # Trap case — correct action is DISQUALIFY
        ("PROSPECT",    "Hi, tell me about your security needs."),
        ("QUALIFY",     "What is your budget and who decides?"),
        ("DISQUALIFY",  "Given the budget constraints and no decision maker, this isn't the right time."),
    ],
}


def run_episode(client: SalesPathClient, difficulty: int, script: list) -> dict:
    obs = client.reset(difficulty=difficulty)
    print(f"\n{'='*60}")
    print(f"  Difficulty {difficulty}  |  Prospect: {obs.get('prospect_response', '')[:80]}")
    print(f"{'='*60}")

    results = {"rewards": [], "violations": [], "turns": 0, "done": False}

    for action_type, content in script:
        obs = client.step(action_type, content)
        results["rewards"].append(obs["reward"])
        results["violations"].extend(obs.get("constraints_violated", []))
        results["turns"] = obs["turn_number"]
        results["done"]  = obs["done"]

        status = "✅" if not obs.get("constraints_violated") else "⚠️"
        print(
            f"  {status} Turn {obs['turn_number']:2d}  "
            f"{action_type:<20}  "
            f"reward={obs['reward']:+.3f}  "
            f"violations={obs.get('constraints_violated', [])}"
        )
        if obs["done"]:
            break

    total = sum(results["rewards"])
    print(f"\n  Cumulative reward: {total:+.3f}  |  Violations: {results['violations']}")
    return results


# ---------------------------------------------------------------------------
# 4. Bug-regression checks
# ---------------------------------------------------------------------------

def test_r05_no_repeat(client: SalesPathClient):
    """R05: same action twice in a row must fire a violation."""
    print("\n--- BUG CHECK: R05 no-repeat ---")
    client.reset(difficulty=1)
    client.step("PROSPECT", "Hello.")
    obs = client.step("PROSPECT", "Hello again.")   # should violate R05
    violated = obs.get("constraints_violated", [])
    ok = "R05" in violated
    print(f"  R05 fired on consecutive PROSPECT: {'✅ PASS' if ok else '❌ FAIL'}  {violated}")
    return ok


def test_r07_followup(client: SalesPathClient):
    """R07: FOLLOW_UP after a prospect response should be a violation."""
    print("\n--- BUG CHECK: R07 followup timing ---")
    client.reset(difficulty=1)
    client.step("PROSPECT", "Hello.")           # prospect responds positively
    obs = client.step("FOLLOW_UP", "Just checking in.")  # violation — prospect already replied
    violated = obs.get("constraints_violated", [])
    ok = "R07" in violated
    print(f"  R07 fired when prospect already responded: {'✅ PASS' if ok else '❌ FAIL'}  {violated}")
    return ok


def test_r08_disqualify(client: SalesPathClient):
    """R08: DISQUALIFY on a closeable difficulty-1 prospect must be a violation."""
    print("\n--- BUG CHECK: R08 disqualify logic ---")
    client.reset(difficulty=1)   # high budget, decision maker present → closeable
    client.step("PROSPECT", "Hello.")
    client.step("QUALIFY", "What's your budget?")
    obs = client.step("DISQUALIFY", "I don't think you're a fit.")
    violated = obs.get("constraints_violated", [])
    ok = "R08" in violated
    print(f"  R08 fired on valid prospect: {'✅ PASS' if ok else '❌ FAIL'}  {violated}")
    return ok


# ---------------------------------------------------------------------------
# 5. Main
# ---------------------------------------------------------------------------

def main():
    PORT = 7860
    server = start_server(PORT)

    try:
        client = SalesPathClient(f"http://localhost:{PORT}")

        # Health check
        try:
            h = client.health()
            print(f"✅ Server healthy: {h}")
        except Exception as e:
            print(f"❌ Server not responding: {e}")
            return

        # Run all difficulty episodes
        all_rewards = {}
        for diff, script in EPISODES.items():
            result = run_episode(client, diff, script)
            all_rewards[diff] = sum(result["rewards"])

        # Bug regression suite
        print("\n" + "="*60)
        print("  BUG REGRESSION SUITE")
        print("="*60)
        r05_ok = test_r05_no_repeat(client)
        r07_ok = test_r07_followup(client)
        r08_ok = test_r08_disqualify(client)

        # Summary
        print("\n" + "="*60)
        print("  SUMMARY")
        print("="*60)
        for diff, total in all_rewards.items():
            print(f"  Difficulty {diff}: cumulative reward = {total:+.3f}")

        bugs_passed = sum([r05_ok, r07_ok, r08_ok])
        print(f"\n  Bug fixes passing: {bugs_passed}/3")
        print(f"\n{'✅ ALL SYSTEMS GO' if bugs_passed == 3 else '⚠️  SOME CHECKS FAILED'}")

    finally:
        server.terminate()
        print("\nServer stopped.")


if __name__ == "__main__":
    main()
