import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from scorecard.core import (
    Model, TaskContext, TaskPhase, AgentRole, OperationalDomain,
    create_decision_support_scorecard
)

# 1. Candidate Models
models = [
    Model(
        name="Frontier-Reasoner-70B",
        input_price_per_1m=15.00,
        output_price_per_1m=30.00,
        avg_ttft_ms=750,
        avg_tbt_ms=12,
        pass_at_1={"decision_support": 0.92},
        max_context_tokens=200000
    ),
    Model(
        name="Workhorse-General-32B",
        input_price_per_1m=2.50,
        output_price_per_1m=5.00,
        avg_ttft_ms=320,
        avg_tbt_ms=7,
        pass_at_1={"decision_support": 0.78},
        max_context_tokens=128000
    ),
    Model(
        name="Lightweight-SLM-8B",
        input_price_per_1m=0.30,
        output_price_per_1m=0.60,
        avg_ttft_ms=180,
        avg_tbt_ms=3,
        pass_at_1={"decision_support": 0.52},
        max_context_tokens=64000
    )
]

scorecard = create_decision_support_scorecard(models)

pipeline_steps = [
    ("Step 1: Background Fact Retrieval", AgentRole.RESEARCHER, TaskPhase.EXPLORATION, 2500, 800),
    ("Step 2: Analysis Synthesis", AgentRole.SYNTHESIZER, TaskPhase.REFINEMENT, 6000, 1500),
    ("Step 3: Audit & Guardrail Verification", AgentRole.VERIFIER, TaskPhase.VALIDATION, 9000, 500),
]

print("=" * 70)
print("SCORECARD MULTI-AGENT PIPELINE EXECUTION (SYNTHETIC WORKFLOW)")
print("=" * 70)

for step_name, role, phase, in_tok, out_tok in pipeline_steps:
    ctx = TaskContext(
        task_id=f"TASK-SYNTH-{role.value.upper()}",
        prompt=f"Synthetic workload for {step_name}",
        agent_role=role,
        phase=phase,
        vertical=OperationalDomain.DECISION_SUPPORT,
        predicted_input_tokens=in_tok,
        predicted_output_tokens=out_tok
    )
    
    chosen_model, snapshot = scorecard.route(ctx)
    top_score = snapshot.models_ranked[0][1]
    
    print(f"\n[+] {step_name}")
    print(f"    Role: {role.value} | Phase: {phase.value}")
    print(f"    Dispatched: {chosen_model} (Composite Score: {top_score:.4f})")
    print(f"    Weights Applied: Quality={snapshot.weights_used['quality']:.2f}, "
          f"Cost={snapshot.weights_used['cost']:.2f}, "
          f"Latency={snapshot.weights_used['latency']:.2f}")

print("\n" + "=" * 70)
print("Pipeline complete. Total decisions logged to immutable audit trail.")
print("=" * 70)
