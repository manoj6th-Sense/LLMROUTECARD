"""
Scorecard-Driven Dynamic Model Router
A multi-criteria, interpretable framework for LLM model routing.
"""

from .core import (
    Scorecard,
    Model,
    Criterion,
    TaskContext,
    ScorecardSnapshot,
    BayesianLDPTracker,
    TaskPhase,
    AgentRole,
    OperationalDomain,
    Vertical,
    create_default_scorecard,
    create_productivity_scorecard,
    create_decision_support_scorecard,
    create_agentic_scorecard,
    create_bfsi_scorecard,
    create_wellness_scorecard,
)

__all__ = [
    "Scorecard",
    "Model",
    "Criterion",
    "TaskContext",
    "ScorecardSnapshot",
    "BayesianLDPTracker",
    "TaskPhase",
    "AgentRole",
    "OperationalDomain",
    "Vertical",
    "create_default_scorecard",
    "create_productivity_scorecard",
    "create_decision_support_scorecard",
    "create_agentic_scorecard",
    "create_bfsi_scorecard",
    "create_wellness_scorecard",
]

__version__ = "0.1.0"
__author__ = "Manoj Nayak"
