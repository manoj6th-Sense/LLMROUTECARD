import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
"""
Scorecard Router - Interactive Demo
====================================
Manoj Nayak, 6th-Sense.in

Run this script to see the Scorecard Router in action across three operational domains:
  1. Agentic Action Domain (High-stakes validation)
  2. Productivity Domain (Code generation & drafting)
  3. Decision Support Domain (Research synthesis)
"""

from scorecard.core import (
    Scorecard, Model, TaskContext,
    AgentRole, TaskPhase, OperationalDomain,
    create_default_scorecard, create_agentic_scorecard, create_productivity_scorecard
)

# =============================================================================
# MODEL POOL (Synthetic Model Zoo)
# =============================================================================

models = [
    Model(
        name="Frontier-Reasoner-70B",
        input_price_per_1m=30.0,
        output_price_per_1m=60.0,
        avg_ttft_ms=800,
        avg_tbt_ms=15,
        pass_at_1={"agentic_action": 0.88, "productivity": 0.82, "decision_support": 0.75},
        confidence_available=True
    ),
    Model(
        name="Workhorse-General-32B",
        input_price_per_1m=15.0,
        output_price_per_1m=30.0,
        avg_ttft_ms=600,
        avg_tbt_ms=12,
        pass_at_1={"agentic_action": 0.82, "productivity": 0.78, "decision_support": 0.70},
        confidence_available=True
    ),
    Model(
        name="Frontier-Max-Reasoner",
        input_price_per_1m=50.0,
        output_price_per_1m=100.0,
        avg_ttft_ms=1200,
        avg_tbt_ms=20,
        pass_at_1={"agentic_action": 0.90, "productivity": 0.85, "decision_support": 0.78},
        confidence_available=True
    ),
    Model(
        name="Lightweight-SLM-8B",
        input_price_per_1m=4.40,
        output_price_per_1m=8.80,
        avg_ttft_ms=500,
        avg_tbt_ms=10,
        pass_at_1={"agentic_action": 0.72, "productivity": 0.68, "decision_support": 0.65},
        confidence_available=False
    ),
]

print("=" * 70)
print("SCORECARD ROUTER - INTERACTIVE DEMO (SYNTHETIC BENCHMARK)")
print("=" * 70)
print()
print("Model Pool:")
print("-" * 70)
for m in models:
    print(f"  {m.name:22s} | ${m.input_price_per_1m:5.2f}/${m.output_price_per_1m:5.2f} per 1M | "
          f"Agentic:{m.pass_at_1['agentic_action']:.0%} Prod:{m.pass_at_1['productivity']:.0%} DecSupp:{m.pass_at_1['decision_support']:.0%}")
print()

# =============================================================================
# TASK 1: CREDIT RISK VALIDATION (Agentic Action Domain)
# =============================================================================

print("=" * 70)
print("TASK 1: RISK MODEL VALIDATION (Agentic Action Domain)")
print("Agent: VERIFIER | Phase: VALIDATION | Domain: AGENTIC_ACTION")
print("=" * 70)

scorecard_agentic = create_agentic_scorecard(models)

task_agentic = TaskContext(
    task_id="TASK-AGENTIC-001",
    prompt="""
    Validate the following PD (Probability of Default) model assumptions:
    1. The model uses a logistic regression with 12 macroeconomic variables.
    2. The through-the-cycle calibration is based on 2008-2023 data.
    3. The downturn LGD estimate is 45% with a 95% confidence interval.
    """,
    agent_role=AgentRole.VERIFIER,
    phase=TaskPhase.VALIDATION,
    vertical=OperationalDomain.AGENTIC_ACTION,
    urgency=False,
    budget_status="normal",
    predicted_input_tokens=800,
    predicted_output_tokens=1200
)

chosen, snapshot = scorecard_agentic.route(task_agentic)

print(f"\nChosen Model: {chosen}")
print(f"Override Triggered: {snapshot.override_triggered}")
if snapshot.override_reason:
    print(f"Override Reason: {snapshot.override_reason}")

print(f"\n--- Dynamic Weights ---")
for k, v in snapshot.weights_used.items():
    print(f"  {k:12s}: {v:.3f}")

print(f"\n--- Full Scorecard Ranking ---")
for rank, (name, score, breakdown) in enumerate(snapshot.models_ranked, 1):
    marker = " <-- CHOSEN" if name == chosen else ""
    print(f"  {rank}. {name:22s} | Composite: {score:.4f}{marker}")
    for criterion, norm_score in breakdown.items():
        print(f"      {criterion:12s}: {norm_score:.4f}")

# =============================================================================
# TASK 2: CODE SYNTHESIS (Productivity Domain)
# =============================================================================

print()
print("=" * 70)
print("TASK 2: CODE REFACTORING (Productivity Domain)")
print("Agent: EXECUTOR | Phase: EXPLORATION | Domain: PRODUCTIVITY")
print("=" * 70)

scorecard_prod = create_productivity_scorecard(models)

task_prod = TaskContext(
    task_id="TASK-PROD-001",
    prompt="""
    Generate a Python function to compute the Gini coefficient for a binary
    classification model. Include type hints, docstring, and unit tests.
    """,
    agent_role=AgentRole.EXECUTOR,
    phase=TaskPhase.EXPLORATION,
    vertical=OperationalDomain.PRODUCTIVITY,
    urgency=False,
    budget_status="normal",
    predicted_input_tokens=300,
    predicted_output_tokens=800
)

chosen, snapshot = scorecard_prod.route(task_prod)

print(f"\nChosen Model: {chosen}")
print(f"Override Triggered: {snapshot.override_triggered}")

print(f"\n--- Dynamic Weights ---")
for k, v in snapshot.weights_used.items():
    print(f"  {k:12s}: {v:.3f}")

print(f"\n--- Full Scorecard Ranking ---")
for rank, (name, score, breakdown) in enumerate(snapshot.models_ranked, 1):
    marker = " <-- CHOSEN" if name == chosen else ""
    print(f"  {rank}. {name:22s} | Composite: {score:.4f}{marker}")
    for criterion, norm_score in breakdown.items():
        print(f"      {criterion:12s}: {norm_score:.4f}")

# =============================================================================
# TASK 3: EMERGENCY BUDGET MODE (Cost Sensitivity)
# =============================================================================

print()
print("=" * 70)
print("TASK 3: EMERGENCY BUDGET OVERRIDE")
print("Agent: RESEARCHER | Phase: EXPLORATION | Budget: EMERGENCY")
print("=" * 70)

scorecard_emergency = create_default_scorecard(models)

task_emergency = TaskContext(
    task_id="TASK-EMERGENCY-001",
    prompt="Extract high-level metadata keywords from technical whitepaper.",
    agent_role=AgentRole.RESEARCHER,
    phase=TaskPhase.EXPLORATION,
    vertical=OperationalDomain.PRODUCTIVITY,
    urgency=True,
    budget_status="emergency",
    predicted_input_tokens=400,
    predicted_output_tokens=200
)

chosen, snapshot = scorecard_emergency.route(task_emergency)

print(f"\nChosen Model: {chosen}")
print(f"Override Triggered: {snapshot.override_triggered}")

print(f"\n--- Dynamic Weights (Emergency Mode) ---")
for k, v in snapshot.weights_used.items():
    print(f"  {k:12s}: {v:.3f}")

print(f"\n--- Full Scorecard Ranking ---")
for rank, (name, score, breakdown) in enumerate(snapshot.models_ranked, 1):
    marker = " <-- CHOSEN" if name == chosen else ""
    print(f"  {rank}. {name:22s} | Composite: {score:.4f}{marker}")
    for criterion, norm_score in breakdown.items():
        print(f"      {criterion:12s}: {norm_score:.4f}")

print()
print("=" * 70)
print("Demo complete! All decisions recorded in immutable audit log.")
print("=" * 70)
