"""
Unit tests for Scorecard Router core engine.
"""

import pytest
from scorecard import (
    Scorecard, Model, TaskContext,
    AgentRole, TaskPhase, Vertical,
    create_default_scorecard, create_bfsi_scorecard, create_wellness_scorecard
)


@pytest.fixture
def sample_models():
    return [
        Model(
            name="Model-A",
            input_price_per_1m=10.0,
            output_price_per_1m=20.0,
            avg_ttft_ms=500,
            avg_tbt_ms=10,
            pass_at_1={"bfsi_risk": 0.90, "wellness": 0.80},
            confidence_available=True
        ),
        Model(
            name="Model-B",
            input_price_per_1m=5.0,
            output_price_per_1m=10.0,
            avg_ttft_ms=300,
            avg_tbt_ms=8,
            pass_at_1={"bfsi_risk": 0.75, "wellness": 0.70},
            confidence_available=False
        ),
    ]


@pytest.fixture
def sample_task():
    return TaskContext(
        task_id="test-001",
        prompt="Validate credit risk model assumptions",
        agent_role=AgentRole.VERIFIER,
        phase=TaskPhase.VALIDATION,
        vertical=Vertical.BFSI_RISK,
        predicted_input_tokens=500,
        predicted_output_tokens=1000
    )


def test_scorecard_creation(sample_models):
    sc = create_default_scorecard(sample_models)
    assert len(sc.models) == 2
    assert len(sc.criteria) == 5


def test_weight_computation(sample_models, sample_task):
    sc = create_bfsi_scorecard(sample_models)
    weights = sc.compute_weights(sample_task)
    assert abs(sum(weights.values()) - 1.0) < 0.01
    assert weights["quality"] > weights["cost"]  # BFSI prioritizes quality


def test_routing_produces_snapshot(sample_models, sample_task):
    sc = create_bfsi_scorecard(sample_models)
    chosen, snapshot = sc.route(sample_task)
    assert chosen in ["Model-A", "Model-B"]
    assert snapshot.task_id == "test-001"
    assert len(snapshot.models_ranked) == 2


def test_override_on_regret_margin(sample_models):
    # Two identical models should trigger regret margin override
    identical = [
        Model("Model-X", 10, 20, 500, 10, {"bfsi_risk": 0.80}, True),
        Model("Model-Y", 10, 20, 500, 10, {"bfsi_risk": 0.80}, True),
    ]
    sc = create_bfsi_scorecard(identical)
    task = TaskContext(
        task_id="test-regret",
        prompt="Analyze",
        agent_role=AgentRole.RESEARCHER,
        phase=TaskPhase.EXPLORATION,
        vertical=Vertical.BFSI_RISK,
        predicted_input_tokens=100,
        predicted_output_tokens=200
    )
    chosen, snapshot = sc.route(task)
    assert snapshot.override_triggered
    assert "Regret margin" in snapshot.override_reason


def test_metrics_computation(sample_models, sample_task):
    sc = create_bfsi_scorecard(sample_models)
    sc.route(sample_task)
    metrics = sc.get_metrics()
    assert metrics["total_decisions"] == 1
    assert "override_rate" in metrics
