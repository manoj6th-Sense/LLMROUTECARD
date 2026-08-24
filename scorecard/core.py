"""
Scorecard-Driven Dynamic Model Router
Core Engine -- Manoj Nayak, 6th Sense
"""

from dataclasses import dataclass, field
from typing import Dict, List, Callable, Optional, Tuple
from enum import Enum
import numpy as np
from datetime import datetime


class TaskPhase(Enum):
    EXPLORATION = "exploration"
    REFINEMENT = "refinement"
    VALIDATION = "validation"


class AgentRole(Enum):
    RESEARCHER = "researcher"
    VERIFIER = "verifier"
    SYNTHESIZER = "synthesizer"
    EXECUTOR = "executor"


class OperationalDomain(Enum):
    PRODUCTIVITY = "productivity"          # Code assistance, internal drafting, content refinement
    DECISION_SUPPORT = "decision_support"  # Research synthesis, financial reporting, policy analysis
    AGENTIC_ACTION = "agentic_action"      # Autonomous underwriting, trade execution, systems actions

    # Backward compatibility aliases
    BFSI_RISK = "bfsi_risk"
    AI_DATA_SCIENCE = "ai_ds"
    WELLNESS = "wellness"


Vertical = OperationalDomain


@dataclass
class Model:
    """A candidate LLM with its pricing and performance metadata."""
    name: str
    input_price_per_1m: float      # USD per 1M input tokens
    output_price_per_1m: float     # USD per 1M output tokens
    avg_ttft_ms: float             # Time to first token
    avg_tbt_ms: float              # Time between tokens
    pass_at_1: Dict[str, float] = field(default_factory=dict)  # task_type -> Pass@1
    confidence_available: bool = False
    max_context_tokens: int = 128000


@dataclass
class Criterion:
    """A single evaluation criterion."""
    name: str
    weight: float
    scorer: Callable[[Model, "TaskContext"], float]
    higher_is_better: bool = True
    normalize: bool = True


@dataclass
class TaskContext:
    """Context for a routing decision."""
    task_id: str
    prompt: str
    agent_role: AgentRole
    phase: TaskPhase
    vertical: Vertical
    urgency: bool = False
    budget_status: str = "normal"  # normal | tight | emergency
    predicted_input_tokens: int = 0
    predicted_output_tokens: int = 0


@dataclass
class BayesianLDPTracker:
    """
    Bayesian Low Default Portfolio (LDP) Tracker.
    Implements Beta-Binomial Conjugacy with Pluto-Tasche (2005) conservative upper failure bound.
    """
    alpha_0: float = 2.0
    beta_0: float = 2.0
    delta: float = 0.05  # 95% confidence level
    history: Dict[str, Tuple[int, int]] = field(default_factory=dict)  # model_name -> (successes, failures)

    def record_outcome(self, model_name: str, success: bool):
        s, f = self.history.get(model_name, (0, 0))
        if success:
            self.history[model_name] = (s + 1, f)
        else:
            self.history[model_name] = (s, f + 1)

    def get_sample_count(self, model_name: str) -> int:
        s, f = self.history.get(model_name, (0, 0))
        return s + f

    def is_cold_start(self, model_name: str, threshold: int = 30) -> bool:
        """Returns True if sample count N < 30 (Regime 2: LDP-BF), False if N >= 30 (Regime 1: ESF)."""
        return self.get_sample_count(model_name) < threshold

    def get_pluto_tasche_upper_bound(self, model_name: str) -> float:
        """
        Conservative upper failure bound under Pluto-Tasche (2005):
        q_upper = 1 - delta^(1 / (N + 1))
        """
        n = self.get_sample_count(model_name)
        return 1.0 - (self.delta ** (1.0 / (n + 1.0)))

    def get_posterior_mean(self, model_name: str) -> float:
        """Expected success probability under Beta-Binomial conjugacy."""
        s, f = self.history.get(model_name, (0, 0))
        return (self.alpha_0 + s) / (self.alpha_0 + self.beta_0 + s + f)


@dataclass
class ScorecardSnapshot:
    """Immutable snapshot of a scorecard decision for auditability."""
    task_id: str
    timestamp: datetime
    models_ranked: List[Tuple[str, float, Dict[str, float]]]  # (name, composite, criteria_scores)
    chosen_model: str
    weights_used: Dict[str, float]
    override_triggered: bool
    override_reason: Optional[str]
    vertical: str
    agent_role: str
    phase: str
    regime: str = "ESF"  # ESF (N >= 30) | LDP-BF (N < 30)
    estimated_cpsr: float = 0.0


class Scorecard:
    """
    A multi-criteria scorecard for dynamic model routing.

    Core innovation: The scorecard is a first-class orchestration primitive --
    ranked, interpretable, auditable, and adjustable by non-technical stakeholders.
    """

    # Static weight templates (can be overridden per instance)
    ROLE_WEIGHTS = {
        AgentRole.RESEARCHER: {"quality": 0.5, "cost": 0.2, "latency": 0.3},
        AgentRole.VERIFIER: {"quality": 0.7, "cost": 0.1, "latency": 0.2},
        AgentRole.SYNTHESIZER: {"quality": 0.4, "cost": 0.3, "latency": 0.3},
        AgentRole.EXECUTOR: {"quality": 0.3, "cost": 0.4, "latency": 0.3},
    }

    PHASE_WEIGHTS = {
        TaskPhase.EXPLORATION: {"quality": 0.4, "cost": 0.4, "latency": 0.2},
        TaskPhase.REFINEMENT: {"quality": 0.6, "cost": 0.2, "latency": 0.2},
        TaskPhase.VALIDATION: {"quality": 0.8, "cost": 0.1, "latency": 0.1},
    }

    VERTICAL_WEIGHTS = {
        OperationalDomain.PRODUCTIVITY: {"quality": 0.2, "cost": 0.5, "latency": 0.3},
        OperationalDomain.DECISION_SUPPORT: {"quality": 0.5, "cost": 0.3, "latency": 0.2},
        OperationalDomain.AGENTIC_ACTION: {"quality": 0.7, "cost": 0.1, "latency": 0.2},
        Vertical.BFSI_RISK: {"quality": 0.7, "cost": 0.2, "latency": 0.1},
        Vertical.AI_DATA_SCIENCE: {"quality": 0.5, "cost": 0.3, "latency": 0.2},
        Vertical.WELLNESS: {"quality": 0.3, "cost": 0.5, "latency": 0.2},
    }

    # Thresholds for override triggers
    REGRET_MARGIN_THRESHOLD = 0.05
    ENTROPY_THRESHOLD = 2.5
    AGREEMENT_THRESHOLD = 0.3

    def __init__(self, models: List[Model], criteria: List[Criterion], ldp_tracker: Optional[BayesianLDPTracker] = None):
        self.models = models
        self.criteria = criteria
        self.ldp_tracker = ldp_tracker or BayesianLDPTracker()
        self.override_log: List[Dict] = []
        self.decision_history: List[ScorecardSnapshot] = []

    def compute_weights(self, context: TaskContext) -> Dict[str, float]:
        """
        Dynamic weight computation: f(role, phase, vertical, urgency, budget).
        Uses multiplicative combination of base templates.
        """
        role_w = self.ROLE_WEIGHTS[context.agent_role]
        phase_w = self.PHASE_WEIGHTS[context.phase]
        vert_w = self.VERTICAL_WEIGHTS[context.vertical]

        # Multiplicative combination (geometric mean-like)
        combined = {}
        for key in role_w:
            base = (role_w[key] * phase_w[key] * vert_w[key]) ** (1/3)

            # Urgency boost: increase latency weight, decrease cost weight
            if context.urgency and key == "latency":
                base = min(base * 1.5, 0.6)
            if context.urgency and key == "cost":
                base *= 0.7

            # Budget constraint: emergency mode
            if context.budget_status == "emergency" and key == "cost":
                base = 0.7
            if context.budget_status == "emergency" and key == "quality":
                base = 0.2

            combined[key] = base

        # Normalize to sum to 1
        total = sum(combined.values())
        return {k: v / total for k, v in combined.items()}

    def score_cost(self, model: Model, context: TaskContext) -> float:
        """
        Empirical cost-per-task, incorporating retry overhead.
        Phi_cost(m_i) = (input_tokens * rate + output_tokens * rate) / success_rate
        """
        input_cost = (context.predicted_input_tokens / 1_000_000) * model.input_price_per_1m
        output_cost = (context.predicted_output_tokens / 1_000_000) * model.output_price_per_1m

        # Use vertical-specific Pass@1 if available, else default
        task_type = context.vertical.value
        pass_rate = model.pass_at_1.get(task_type, 0.7)

        effective_cost = (input_cost + output_cost) / max(pass_rate, 0.1)
        return effective_cost

    def score_quality(self, model: Model, context: TaskContext) -> float:
        """
        Quality = alpha * Pass@1 + beta * confidence_score
        """
        task_type = context.vertical.value
        pass_rate = model.pass_at_1.get(task_type, 0.7)

        # Confidence score: 0.5 if not available, else estimated from Pass@1 correlation
        confidence = 0.5 if not model.confidence_available else pass_rate * 0.9

        return 0.7 * pass_rate + 0.3 * confidence

    def score_latency(self, model: Model, context: TaskContext) -> float:
        """
        Latency = gamma * TTFT + delta * TBT * predicted_output_tokens
        Returns total estimated latency in seconds (lower is better).
        """
        ttft_s = model.avg_ttft_ms / 1000
        tbt_s = model.avg_tbt_ms / 1000
        total_latency = ttft_s + tbt_s * context.predicted_output_tokens
        return total_latency

    def score_entropy(self, context: TaskContext) -> float:
        """
        Task entropy: measures ambiguity in task interpretation.
        High entropy -> conservative model selection.
        Simplified: based on prompt length and complexity markers.
        """
        prompt = context.prompt
        # Heuristic: longer, more complex prompts have higher entropy
        length_factor = min(len(prompt) / 1000, 3.0)
        complexity_markers = sum(1 for marker in ["if", "compare", "analyze", "evaluate", "synthesize"]
                                   if marker in prompt.lower())
        return length_factor * (1 + 0.2 * complexity_markers)

    def score_agreement(self, model: Model, context: TaskContext,
                        all_outputs: Optional[Dict[str, str]] = None) -> float:
        """
        Agent agreement: how much does this model agree with others?
        Requires outputs from all models on the same task.
        """
        if all_outputs is None or len(all_outputs) < 2:
            return 0.5  # Neutral if no comparison data

        model_output = all_outputs.get(model.name, "")
        similarities = []
        for other_name, other_output in all_outputs.items():
            if other_name != model.name:
                # Simplified: Jaccard similarity on token sets
                set_a = set(model_output.lower().split())
                set_b = set(other_output.lower().split())
                if len(set_a | set_b) > 0:
                    sim = len(set_a & set_b) / len(set_a | set_b)
                else:
                    sim = 0
                similarities.append(sim)

        return np.mean(similarities) if similarities else 0.5

    def normalize_scores(self, scores: Dict[str, float], higher_is_better: bool = True) -> Dict[str, float]:
        """Min-max normalization to [0,1]."""
        values = list(scores.values())
        min_val, max_val = min(values), max(values)

        if max_val == min_val:
            return {k: 0.5 for k in scores}

        normalized = {}
        for k, v in scores.items():
            norm = (v - min_val) / (max_val - min_val)
            if not higher_is_better:
                norm = 1 - norm
            normalized[k] = norm

        return normalized

    def rank_models(self, context: TaskContext,
                    all_outputs: Optional[Dict[str, str]] = None) -> Tuple[List[Tuple[str, float, Dict]], bool, Optional[str]]:
        """
        Main routing decision: rank all models and select the best.
        Returns: (ranked_models, override_triggered, override_reason)
        """
        weights = self.compute_weights(context)

        # Compute raw scores for each criterion
        raw_scores = {c.name: {} for c in self.criteria}

        for model in self.models:
            for criterion in self.criteria:
                if criterion.name == "cost":
                    raw_scores[criterion.name][model.name] = self.score_cost(model, context)
                elif criterion.name == "quality":
                    raw_scores[criterion.name][model.name] = self.score_quality(model, context)
                elif criterion.name == "latency":
                    raw_scores[criterion.name][model.name] = self.score_latency(model, context)
                elif criterion.name == "entropy":
                    raw_scores[criterion.name][model.name] = self.score_entropy(context)
                elif criterion.name == "agreement":
                    raw_scores[criterion.name][model.name] = self.score_agreement(model, context, all_outputs)
                else:
                    raw_scores[criterion.name][model.name] = criterion.scorer(model, context)

        # Normalize each criterion
        normalized = {}
        for criterion in self.criteria:
            normalized[criterion.name] = self.normalize_scores(
                raw_scores[criterion.name],
                higher_is_better=criterion.higher_is_better
            )

        # Compute composite scores
        composite = {}
        for model in self.models:
            score = 0
            for criterion in self.criteria:
                weight = weights.get(criterion.name, 1.0 / len(self.criteria))
                score += weight * normalized[criterion.name][model.name]
            composite[model.name] = score

        # Rank models
        ranked = sorted(composite.items(), key=lambda x: x[1], reverse=True)

        # Check override conditions
        override = False
        override_reason = None

        # Regret margin: top two models too close?
        if len(ranked) >= 2:
            regret = ranked[0][1] - ranked[1][1]
            if regret < self.REGRET_MARGIN_THRESHOLD:
                override = True
                override_reason = f"Regret margin too small ({regret:.4f})"

        # Task entropy too high?
        entropy = raw_scores.get("entropy", {}).get(ranked[0][0], 0)
        if entropy > self.ENTROPY_THRESHOLD:
            override = True
            override_reason = f"Task entropy too high ({entropy:.2f})"

        # Agreement too low?
        agreement = raw_scores.get("agreement", {}).get(ranked[0][0], 0.5)
        if agreement < self.AGREEMENT_THRESHOLD:
            override = True
            override_reason = f"Agent agreement too low ({agreement:.2f})"

        # Build detailed ranking with per-criterion breakdown
        ranked_detailed = []
        for model_name, comp_score in ranked:
            criteria_breakdown = {
                c.name: {
                    "raw": raw_scores[c.name][model_name],
                    "normalized": normalized[c.name][model_name]
                }
                for c in self.criteria
            }
            ranked_detailed.append((model_name, comp_score, criteria_breakdown))

        chosen_name = ranked[0][0]
        regime_type = "LDP-BF" if self.ldp_tracker.is_cold_start(chosen_name) else "ESF"
        
        # Estimate CPSR for chosen model
        chosen_m_obj = next((m for m in self.models if m.name == chosen_name), None)
        cpsr_val = 0.0
        if chosen_m_obj:
            p_in = chosen_m_obj.input_price_per_1m / 1e6
            p_out = chosen_m_obj.output_price_per_1m / 1e6
            pass_r = chosen_m_obj.pass_at_1.get(context.vertical.value, 0.7)
            pass_r = max(pass_r, 0.01)
            cpsr_val = (context.predicted_input_tokens * p_in + context.predicted_output_tokens * p_out) / pass_r

        # Create snapshot
        snapshot = ScorecardSnapshot(
            task_id=context.task_id,
            timestamp=datetime.now(),
            models_ranked=[(m, s, {k: v["normalized"] for k, v in d.items()})
                          for m, s, d in ranked_detailed],
            chosen_model=chosen_name,
            weights_used=weights,
            override_triggered=override,
            override_reason=override_reason,
            vertical=context.vertical.value,
            agent_role=context.agent_role.value,
            phase=context.phase.value,
            regime=regime_type,
            estimated_cpsr=cpsr_val
        )
        self.decision_history.append(snapshot)

        return ranked_detailed, override, override_reason

    def route(self, context: TaskContext,
              all_outputs: Optional[Dict[str, str]] = None) -> Tuple[str, ScorecardSnapshot]:
        """
        Main entry point: route a task to the best model.
        Returns: (chosen_model_name, snapshot)
        """
        ranked, override, reason = self.rank_models(context, all_outputs)
        chosen = ranked[0][0]

        if override:
            self.override_log.append({
                "task_id": context.task_id,
                "chosen": chosen,
                "reason": reason,
                "ranked": [(m, s) for m, s, _ in ranked]
            })

        return chosen, self.decision_history[-1]

    def get_metrics(self) -> Dict:
        """Compute routing metrics from decision history."""
        if not self.decision_history:
            return {}

        total = len(self.decision_history)
        overrides = sum(1 for d in self.decision_history if d.override_triggered)

        return {
            "total_decisions": total,
            "override_count": overrides,
            "override_rate": overrides / total,
            "avg_top_score": np.mean([d.models_ranked[0][1] for d in self.decision_history]),
            "avg_regret_margin": np.mean([
                d.models_ranked[0][1] - d.models_ranked[1][1]
                for d in self.decision_history if len(d.models_ranked) > 1
            ]),
        }


# --- Convenience factory functions ---

def create_default_scorecard(models: List[Model]) -> Scorecard:
    """Create a scorecard with the default criteria set."""
    criteria = [
        Criterion("quality", 0.4, lambda m, c: 0.7, higher_is_better=True),
        Criterion("cost", 0.3, lambda m, c: 0.5, higher_is_better=False),
        Criterion("latency", 0.2, lambda m, c: 0.3, higher_is_better=False),
        Criterion("entropy", 0.05, lambda m, c: 0.5, higher_is_better=False),
        Criterion("agreement", 0.05, lambda m, c: 0.5, higher_is_better=True),
    ]
    return Scorecard(models, criteria)


def create_productivity_scorecard(models: List[Model]) -> Scorecard:
    """Cost-optimized, throughput-focused scorecard for productivity tasks (coding, drafting)."""
    criteria = [
        Criterion("quality", 0.20, lambda m, c: 0.7, higher_is_better=True),
        Criterion("cost", 0.40, lambda m, c: 0.5, higher_is_better=False),
        Criterion("latency", 0.35, lambda m, c: 0.3, higher_is_better=False),
        Criterion("entropy", 0.025, lambda m, c: 0.5, higher_is_better=False),
        Criterion("agreement", 0.025, lambda m, c: 0.5, higher_is_better=True),
    ]
    return Scorecard(models, criteria)


def create_decision_support_scorecard(models: List[Model]) -> Scorecard:
    """Balanced scorecard for decision support tasks (research synthesis, policy analysis)."""
    criteria = [
        Criterion("quality", 0.45, lambda m, c: 0.7, higher_is_better=True),
        Criterion("cost", 0.25, lambda m, c: 0.5, higher_is_better=False),
        Criterion("latency", 0.20, lambda m, c: 0.3, higher_is_better=False),
        Criterion("entropy", 0.05, lambda m, c: 0.5, higher_is_better=False),
        Criterion("agreement", 0.05, lambda m, c: 0.5, higher_is_better=True),
    ]
    return Scorecard(models, criteria)


def create_agentic_scorecard(models: List[Model]) -> Scorecard:
    """High-quality, safety-dominated scorecard for autonomous agentic decisions."""
    criteria = [
        Criterion("quality", 0.70, lambda m, c: 0.7, higher_is_better=True),
        Criterion("cost", 0.05, lambda m, c: 0.5, higher_is_better=False),
        Criterion("latency", 0.10, lambda m, c: 0.3, higher_is_better=False),
        Criterion("entropy", 0.075, lambda m, c: 0.5, higher_is_better=False),
        Criterion("agreement", 0.075, lambda m, c: 0.5, higher_is_better=True),
    ]
    return Scorecard(models, criteria)


# Backward compatibility aliases
create_bfsi_scorecard = create_agentic_scorecard
create_wellness_scorecard = create_productivity_scorecard

