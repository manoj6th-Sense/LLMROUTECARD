import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
"""
Evaluation Protocol for Scorecard Router
Statistical Testing Framework
Manoj Nayak, 6th Sense
"""

import numpy as np
from typing import List, Dict, Callable, Tuple
from dataclasses import dataclass
from scipy import stats
from scorecard import Model, TaskContext, Scorecard


@dataclass
class EvaluationResult:
    """Results from a single evaluation run."""
    method_name: str
    sufficiency_rates: List[float]
    cpsr_values: List[float]
    latency_values: List[float]
    override_rates: List[float]

    @property
    def mean_sr(self) -> float:
        return np.mean(self.sufficiency_rates)

    @property
    def std_sr(self) -> float:
        return np.std(self.sufficiency_rates)

    @property
    def mean_cpsr(self) -> float:
        return np.mean(self.cpsr_values)

    @property
    def std_cpsr(self) -> float:
        return np.std(self.cpsr_values)

    @property
    def mean_latency(self) -> float:
        return np.mean(self.latency_values)

    @property
    def mean_override(self) -> float:
        return np.mean(self.override_rates) if self.override_rates else 0.0


def generate_synthetic_task_set(
    n_tasks: int = 1000,
    verticals: List[str] = None,
    seed: int = 42
) -> List[TaskContext]:
    """
    Generate a synthetic task set for benchmarking.
    Tasks vary in complexity, urgency, and token requirements.
    """
    if verticals is None:
        verticals = ["bfsi_risk", "ai_ds", "wellness"]

    np.random.seed(seed)
    tasks = []

    from scorecard import Vertical, AgentRole, TaskPhase

    vertical_map = {
        "bfsi_risk": Vertical.BFSI_RISK,
        "ai_ds": Vertical.AI_DATA_SCIENCE,
        "wellness": Vertical.WELLNESS
    }

    role_map = {
        "researcher": AgentRole.RESEARCHER,
        "verifier": AgentRole.VERIFIER,
        "synthesizer": AgentRole.SYNTHESIZER,
        "executor": AgentRole.EXECUTOR
    }

    phase_map = {
        "exploration": TaskPhase.EXPLORATION,
        "refinement": TaskPhase.REFINEMENT,
        "validation": TaskPhase.VALIDATION
    }

    prompts = {
        "bfsi_risk": [
            "Validate PD model assumptions under Basel III requirements",
            "Analyze macroeconomic stress test scenarios for credit portfolio",
            "Review IRB model calibration and downturn LGD estimates",
            "Assess regulatory compliance gaps in ECL model",
            "Evaluate model risk management framework documentation"
        ],
        "ai_ds": [
            "Generate Python function for Gini coefficient computation",
            "Implement cross-validation pipeline for binary classifier",
            "Create feature engineering script for credit risk data",
            "Build hyperparameter tuning grid for XGBoost model",
            "Develop SHAP explainability dashboard for model predictions"
        ],
        "wellness": [
            "Write Instagram caption for new stress tracking feature",
            "Draft email newsletter about sleep quality improvements",
            "Create product description for HRV monitoring wearable",
            "Write blog post on mindfulness meditation benefits",
            "Generate social media content for wellness challenge"
        ]
    }

    for i in range(n_tasks):
        vertical_name = np.random.choice(verticals)
        vertical = vertical_map[vertical_name]

        # Task complexity affects token counts
        complexity = np.random.choice(["simple", "medium", "complex"], p=[0.3, 0.5, 0.2])
        if complexity == "simple":
            input_tokens = np.random.randint(100, 300)
            output_tokens = np.random.randint(200, 500)
        elif complexity == "medium":
            input_tokens = np.random.randint(300, 800)
            output_tokens = np.random.randint(500, 1200)
        else:
            input_tokens = np.random.randint(800, 2000)
            output_tokens = np.random.randint(1200, 3000)

        # Role and phase distribution
        role_name = np.random.choice(list(role_map.keys()))
        phase_name = np.random.choice(list(phase_map.keys()))

        # Urgency and budget
        urgency = np.random.random() < 0.15
        budget_status = np.random.choice(
            ["normal", "tight", "emergency"],
            p=[0.7, 0.2, 0.1]
        )

        task = TaskContext(
            task_id=f"task-{i:04d}",
            prompt=np.random.choice(prompts[vertical_name]),
            agent_role=role_map[role_name],
            phase=phase_map[phase_name],
            vertical=vertical,
            urgency=urgency,
            budget_status=budget_status,
            predicted_input_tokens=input_tokens,
            predicted_output_tokens=output_tokens
        )
        tasks.append(task)

    return tasks


def run_monte_carlo_evaluation(
    models: List[Model],
    router: Callable,
    router_name: str,
    n_runs: int = 10,
    tasks_per_run: int = 1000,
    quality_threshold: float = 0.8
) -> EvaluationResult:
    """
    Run Monte Carlo evaluation with multiple random seeds.
    Returns statistical distribution of metrics.
    """
    sr_list = []
    cpsr_list = []
    latency_list = []
    override_list = []

    for run in range(n_runs):
        tasks = generate_synthetic_task_set(
            n_tasks=tasks_per_run,
            seed=run * 1000
        )

        costs = []
        qualities = []
        latencies = []
        overrides = []

        for task in tasks:
            task_type = task.vertical.value

            # Route the task
            if hasattr(router, 'route'):
                if router_name == "scorecard":
                    chosen, snapshot = router.route(task)
                    overrides.append(1 if snapshot.override_triggered else 0)
                else:
                    chosen, _ = router.route(task)
                    overrides.append(0)
            else:
                chosen = router(task)
                overrides.append(0)

            # Find chosen model
            model = next(m for m in models if m.name == chosen)

            # Compute metrics
            input_cost = (task.predicted_input_tokens / 1_000_000) * model.input_price_per_1m
            output_cost = (task.predicted_output_tokens / 1_000_000) * model.output_price_per_1m
            pass_rate = model.pass_at_1.get(task_type, 0.7)
            effective_cost = (input_cost + output_cost) / max(pass_rate, 0.1)

            quality = model.pass_at_1.get(task_type, 0.7)
            latency = (model.avg_ttft_ms / 1000) + (model.avg_tbt_ms / 1000) * task.predicted_output_tokens

            costs.append(effective_cost)
            qualities.append(quality)
            latencies.append(latency)

        # Aggregate per-run
        sufficient = sum(1 for q in qualities if q >= quality_threshold)
        sr_list.append(sufficient / len(tasks) * 100)
        cpsr_list.append(sum(costs) / sufficient if sufficient > 0 else float('inf'))
        latency_list.append(np.mean(latencies))
        override_list.append(np.mean(overrides) * 100)

    return EvaluationResult(
        method_name=router_name,
        sufficiency_rates=sr_list,
        cpsr_values=cpsr_list,
        latency_values=latency_list,
        override_rates=override_list
    )


def paired_t_test(
    result_a: EvaluationResult,
    result_b: EvaluationResult,
    metric: str = "cpsr"
) -> Tuple[float, float]:
    """
    Perform paired t-test between two methods.
    Returns (t_statistic, p_value).
    """
    if metric == "sr":
        values_a = result_a.sufficiency_rates
        values_b = result_b.sufficiency_rates
    elif metric == "cpsr":
        values_a = result_a.cpsr_values
        values_b = result_b.cpsr_values
    elif metric == "latency":
        values_a = result_a.latency_values
        values_b = result_b.latency_values
    else:
        raise ValueError(f"Unknown metric: {metric}")

    t_stat, p_value = stats.ttest_rel(values_a, values_b)
    return t_stat, p_value


def cohens_d(result_a: EvaluationResult, result_b: EvaluationResult, metric: str = "cpsr") -> float:
    """
    Compute Cohen's d effect size.
    """
    if metric == "sr":
        values_a = result_a.sufficiency_rates
        values_b = result_b.sufficiency_rates
    elif metric == "cpsr":
        values_a = result_a.cpsr_values
        values_b = result_b.cpsr_values
    else:
        raise ValueError(f"Unknown metric: {metric}")

    mean_diff = np.mean(values_a) - np.mean(values_b)
    pooled_std = np.sqrt((np.std(values_a)**2 + np.std(values_b)**2) / 2)
    return mean_diff / pooled_std if pooled_std > 0 else 0


def generate_report(results: Dict[str, EvaluationResult]) -> str:
    """
    Generate a formatted evaluation report with statistical comparisons.
    """
    lines = []
    lines.append("=" * 80)
    lines.append("SCORECARD ROUTER - EVALUATION REPORT")
    lines.append("=" * 80)
    lines.append("")

    # Summary table
    lines.append("PERFORMANCE SUMMARY")
    lines.append("-" * 80)
    lines.append(f"{'Method':<20s} {'SR (%)':<12s} {'CPSR ($)':<12s} {'Latency (s)':<12s} {'Override (%)':<12s}")
    lines.append("-" * 80)

    for name, result in results.items():
        lines.append(
            f"{name:<20s} "
            f"{result.mean_sr:>6.1f} +/- {result.std_sr:<4.1f}   "
            f"{result.mean_cpsr:>6.2f} +/- {result.std_cpsr:<4.2f}   "
            f"{result.mean_latency:>6.2f}       "
            f"{result.mean_override:>6.1f}"
        )

    lines.append("")
    lines.append("=" * 80)
    lines.append("STATISTICAL SIGNIFICANCE TESTS")
    lines.append("=" * 80)
    lines.append("")

    # Pairwise comparisons with Scorecard
    if "scorecard" in results:
        scorecard_result = results["scorecard"]
        for name, result in results.items():
            if name == "scorecard":
                continue

            lines.append(f"\nScorecard vs {name}:")
            lines.append("-" * 40)

            for metric in ["sr", "cpsr"]:
                t_stat, p_value = paired_t_test(scorecard_result, result, metric)
                effect = cohens_d(scorecard_result, result, metric)

                significance = "***" if p_value < 0.001 else "**" if p_value < 0.01 else "*" if p_value < 0.05 else "ns"

                lines.append(f"  {metric.upper():<8s}: t={t_stat:>7.3f}, p={p_value:>8.5f} {significance}, d={effect:>6.3f}")

    lines.append("")
    lines.append("=" * 80)
    lines.append("INTERPRETATION")
    lines.append("=" * 80)
    lines.append("")
    lines.append("Significance: *** p<0.001, ** p<0.01, * p<0.05, ns = not significant")
    lines.append("Effect size: d<0.2 small, 0.2-0.8 medium, >0.8 large")
    lines.append("")

    return "\n".join(lines)


# =============================================================================
# EXAMPLE USAGE
# =============================================================================

if __name__ == "__main__":
    from scorecard import create_bfsi_scorecard
    from benchmarks.baseline_routers import AlwaysStrongRouter, AlwaysCheapRouter

    # Define models
    models = [
        Model("GPT-5.6-Sol", 30.0, 60.0, 800, 15,
              {"bfsi_risk": 0.88, "ai_ds": 0.82, "wellness": 0.75}, True),
        Model("Kimi-K3", 15.0, 30.0, 600, 12,
              {"bfsi_risk": 0.82, "ai_ds": 0.78, "wellness": 0.70}, True),
        Model("Claude-Fable-5", 50.0, 100.0, 1200, 20,
              {"bfsi_risk": 0.90, "ai_ds": 0.85, "wellness": 0.78}, True),
        Model("GLM-5.2", 4.40, 8.80, 500, 10,
              {"bfsi_risk": 0.72, "ai_ds": 0.68, "wellness": 0.65}, False),
    ]

    # Define routers
    scorecard = create_bfsi_scorecard(models)
    always_strong = AlwaysStrongRouter(models)
    always_cheap = AlwaysCheapRouter(models)

    # Run evaluation (reduced for demo)
    print("Running Monte Carlo evaluation...")
    print("This may take a few minutes...")

    results = {
        "scorecard": run_monte_carlo_evaluation(models, scorecard, "scorecard", n_runs=5),
        "always_strong": run_monte_carlo_evaluation(models, always_strong, "always_strong", n_runs=5),
        "always_cheap": run_monte_carlo_evaluation(models, always_cheap, "always_cheap", n_runs=5),
    }

    # Generate report
    report = generate_report(results)
    print(report)
