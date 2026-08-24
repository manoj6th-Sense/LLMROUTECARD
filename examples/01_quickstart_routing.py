import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from scorecard.core import (
    Model, TaskContext, TaskPhase, AgentRole, OperationalDomain,
    create_productivity_scorecard
)

# 1. Define Candidate Model Pool (Synthetic Pricing & Benchmarks)
models = [
    Model(
        name="Frontier-Reasoner-70B",
        input_price_per_1m=15.00,
        output_price_per_1m=30.00,
        avg_ttft_ms=750,
        avg_tbt_ms=12,
        pass_at_1={"productivity": 0.85, "decision_support": 0.88, "agentic_action": 0.94},
        max_context_tokens=200000
    ),
    Model(
        name="Workhorse-General-32B",
        input_price_per_1m=2.50,
        output_price_per_1m=5.00,
        avg_ttft_ms=320,
        avg_tbt_ms=7,
        pass_at_1={"productivity": 0.72, "decision_support": 0.76, "agentic_action": 0.81},
        max_context_tokens=128000
    ),
    Model(
        name="Lightweight-SLM-8B",
        input_price_per_1m=0.30,
        output_price_per_1m=0.60,
        avg_ttft_ms=180,
        avg_tbt_ms=3,
        pass_at_1={"productivity": 0.58, "decision_support": 0.50, "agentic_action": 0.42},
        max_context_tokens=64000
    )
]

# 2. Instantiate Scorecard for Productivity Domain
scorecard = create_productivity_scorecard(models)

# 3. Create Synthetic Task Context
context = TaskContext(
    task_id="SYNTH-TASK-001",
    prompt="Refactor Python abstract base class to support async stream iterator.",
    agent_role=AgentRole.EXECUTOR,
    phase=TaskPhase.REFINEMENT,
    vertical=OperationalDomain.PRODUCTIVITY,
    urgency=False,
    budget_status="normal",
    predicted_input_tokens=1500,
    predicted_output_tokens=400
)

# 4. Route Task and Inspect Immutable Audit Snapshot
chosen_model_name, snapshot = scorecard.route(context)

print("=" * 60)
print(f"Task ID: {context.task_id} ({context.vertical.value})")
print(f"Chosen Model: {chosen_model_name}")
print(f"Override Triggered: {snapshot.override_triggered}")
print("=" * 60)
print("\n--- Model Scorecard Rankings ---")
for rank, (name, composite, details) in enumerate(snapshot.models_ranked, 1):
    print(f"  {rank}. {name}: Composite Score = {composite:.4f}")
    for criterion, val in details.items():
        print(f"      - {criterion}: {val:.4f}")

print("\n--- Calibrated AHP Weights ---")
for criterion, weight in snapshot.weights_used.items():
    print(f"  {criterion}: {weight:.3f}")
