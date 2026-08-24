import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
"""
Baseline Router Implementations for Comparative Evaluation
Manoj Nayak, 6th Sense

Implements:
- AlwaysStrong: Routes to highest-quality model
- AlwaysCheap: Routes to lowest-cost model  
- AHP_SAW: Binary MCDM router (cheap vs strong)
- AMRO_S_Simplified: Ant-colony inspired path selection
"""

from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional
from scorecard import Model, TaskContext


class AlwaysStrongRouter:
    """Always routes to the model with highest Pass@1 for the task vertical."""

    def __init__(self, models: List[Model]):
        self.models = models

    def route(self, context: TaskContext) -> Tuple[str, Dict]:
        task_type = context.vertical.value
        best_model = max(self.models, key=lambda m: m.pass_at_1.get(task_type, 0))
        return best_model.name, {
            "method": "always_strong",
            "chosen": best_model.name,
            "pass_at_1": best_model.pass_at_1.get(task_type, 0)
        }


class AlwaysCheapRouter:
    """Always routes to the model with lowest effective cost per task."""

    def __init__(self, models: List[Model]):
        self.models = models

    def route(self, context: TaskContext) -> Tuple[str, Dict]:
        task_type = context.vertical.value

        def effective_cost(m: Model) -> float:
            input_cost = (context.predicted_input_tokens / 1_000_000) * m.input_price_per_1m
            output_cost = (context.predicted_output_tokens / 1_000_000) * m.output_price_per_1m
            pass_rate = m.pass_at_1.get(task_type, 0.7)
            return (input_cost + output_cost) / max(pass_rate, 0.1)

        best_model = min(self.models, key=effective_cost)
        return best_model.name, {
            "method": "always_cheap",
            "chosen": best_model.name,
            "cost": effective_cost(best_model)
        }


class AHP_SAWRouter:
    """
    AHP-SAW Binary Router
    Multi-criteria decision making between TWO models only (cheap vs strong).
    Based on: AHP weights + SAW scoring with confidence margin and risk veto.
    """

    def __init__(self, cheap_model: Model, strong_model: Model):
        self.cheap = cheap_model
        self.strong = strong_model
        # Fixed AHP weights (from literature)
        self.weights = {"quality": 0.5, "cost": 0.3, "latency": 0.2}
        self.confidence_margin = 0.1
        self.risk_veto_threshold = 0.6

    def route(self, context: TaskContext) -> Tuple[str, Dict]:
        task_type = context.vertical.value

        # Compute criteria for both models
        def compute_scores(model: Model) -> Dict[str, float]:
            # Quality: Pass@1
            quality = model.pass_at_1.get(task_type, 0.7)

            # Cost: effective cost (inverted, lower is better)
            input_cost = (context.predicted_input_tokens / 1_000_000) * model.input_price_per_1m
            output_cost = (context.predicted_output_tokens / 1_000_000) * model.output_price_per_1m
            pass_rate = model.pass_at_1.get(task_type, 0.7)
            cost_raw = (input_cost + output_cost) / max(pass_rate, 0.1)
            cost = 1.0 / (1.0 + cost_raw)  # Invert and normalize roughly

            # Latency: total time (inverted)
            latency_raw = (model.avg_ttft_ms / 1000) + (model.avg_tbt_ms / 1000) * context.predicted_output_tokens
            latency = 1.0 / (1.0 + latency_raw)

            return {"quality": quality, "cost": cost, "latency": latency}

        cheap_scores = compute_scores(self.cheap)
        strong_scores = compute_scores(self.strong)

        # SAW scoring
        cheap_total = sum(self.weights[k] * cheap_scores[k] for k in self.weights)
        strong_total = sum(self.weights[k] * strong_scores[k] for k in self.weights)

        # Confidence margin: if scores are too close, default to strong
        if abs(strong_total - cheap_total) < self.confidence_margin:
            chosen = self.strong.name
            reason = "confidence_margin"
        # Risk veto: if cheap model quality is below threshold, veto to strong
        elif cheap_scores["quality"] < self.risk_veto_threshold:
            chosen = self.strong.name
            reason = "risk_veto"
        else:
            chosen = self.cheap.name if cheap_total > strong_total else self.strong.name
            reason = "saw_score"

        return chosen, {
            "method": "ahp_saw",
            "chosen": chosen,
            "cheap_score": cheap_total,
            "strong_score": strong_total,
            "reason": reason
        }


class AMRO_S_Simplified:
    """
    Simplified AMRO-S-inspired router.
    Uses pheromone-inspired weights that evolve based on task outcomes.
    This is a simplified version for benchmarking purposes.
    """

    def __init__(self, models: List[Model], learning_rate: float = 0.1):
        self.models = models
        self.learning_rate = learning_rate
        # Initialize pheromone levels (preference weights)
        self.pheromones = {m.name: 1.0 for m in models}
        self.history: List[Dict] = []

    def route(self, context: TaskContext) -> Tuple[str, Dict]:
        task_type = context.vertical.value

        # Compute base scores (quality - cost tradeoff)
        base_scores = {}
        for model in self.models:
            quality = model.pass_at_1.get(task_type, 0.7)
            input_cost = (context.predicted_input_tokens / 1_000_000) * model.input_price_per_1m
            output_cost = (context.predicted_output_tokens / 1_000_000) * model.output_price_per_1m
            pass_rate = model.pass_at_1.get(task_type, 0.7)
            cost = (input_cost + output_cost) / max(pass_rate, 0.1)

            # Pheromone-weighted score
            base_scores[model.name] = self.pheromones[model.name] * (quality - 0.1 * cost)

        chosen = max(base_scores, key=base_scores.get)

        # Simulate feedback (in production, this would come from actual outcomes)
        # For benchmarking, we use Pass@1 as proxy for success
        success = self.models[[m.name for m in self.models].index(chosen)].pass_at_1.get(task_type, 0.7)

        # Update pheromones
        for name in self.pheromones:
            if name == chosen:
                self.pheromones[name] += self.learning_rate * success
            else:
                self.pheromones[name] *= (1 - self.learning_rate * 0.1)  # Evaporation

        self.history.append({
            "task_id": context.task_id,
            "chosen": chosen,
            "pheromones": dict(self.pheromones),
            "success": success
        })

        return chosen, {
            "method": "amro_s",
            "chosen": chosen,
            "pheromones": dict(self.pheromones),
            "base_score": base_scores[chosen]
        }

    def get_pheromone_stats(self) -> Dict:
        return {
            "final_pheromones": dict(self.pheromones),
            "history_length": len(self.history),
            "avg_success": sum(h["success"] for h in self.history) / len(self.history) if self.history else 0
        }


def run_benchmark(
    models: List[Model],
    tasks: List[TaskContext],
    scorecard_router,  # Your Scorecard instance
    cheap_model: Model,
    strong_model: Model
) -> Dict:
    """
    Run all baseline routers on the same task set and compare metrics.
    """
    routers = {
        "always_strong": AlwaysStrongRouter(models),
        "always_cheap": AlwaysCheapRouter(models),
        "ahp_saw": AHP_SAWRouter(cheap_model, strong_model),
        "amro_s": AMRO_S_Simplified(models),
        "scorecard": scorecard_router
    }

    results = {name: {"choices": [], "costs": [], "qualities": [], "latencies": []} 
               for name in routers}

    for task in tasks:
        task_type = task.vertical.value

        for name, router in routers.items():
            if name == "scorecard":
                chosen, snapshot = router.route(task)
            else:
                chosen, _ = router.route(task)

            # Find chosen model
            model = next(m for m in models if m.name == chosen)

            # Compute actual cost
            input_cost = (task.predicted_input_tokens / 1_000_000) * model.input_price_per_1m
            output_cost = (task.predicted_output_tokens / 1_000_000) * model.output_price_per_1m
            pass_rate = model.pass_at_1.get(task_type, 0.7)
            effective_cost = (input_cost + output_cost) / max(pass_rate, 0.1)

            # Quality
            quality = model.pass_at_1.get(task_type, 0.7)

            # Latency
            latency = (model.avg_ttft_ms / 1000) + (model.avg_tbt_ms / 1000) * task.predicted_output_tokens

            results[name]["choices"].append(chosen)
            results[name]["costs"].append(effective_cost)
            results[name]["qualities"].append(quality)
            results[name]["latencies"].append(latency)

    # Aggregate metrics
    metrics = {}
    for name in routers:
        costs = results[name]["costs"]
        qualities = results[name]["qualities"]
        latencies = results[name]["latencies"]

        # Sufficiency Rate: tasks where quality >= 0.8 (threshold)
        sufficient = sum(1 for q in qualities if q >= 0.8)
        total_cost = sum(costs)

        metrics[name] = {
            "sufficiency_rate": sufficient / len(tasks) * 100,
            "cpsr": total_cost / sufficient if sufficient > 0 else float('inf'),
            "avg_cost": sum(costs) / len(costs),
            "avg_quality": sum(qualities) / len(qualities),
            "avg_latency": sum(latencies) / len(latencies),
            "model_distribution": {m: results[name]["choices"].count(m) / len(tasks) * 100 
                                   for m in set(results[name]["choices"])}
        }

    return metrics
