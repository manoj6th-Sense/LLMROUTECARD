# LLM-RouteCard

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python: 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

**Explainable model routing for multi-agent LLM systems, using ideas from bank credit-risk scorecards.**

LLM-RouteCard picks a model for each step of an agent pipeline and records why it was picked. It scores every candidate on quality, cost and latency, with weights that depend on the agent's role, the task phase and the operational domain.

It is written for teams, especially in banking, insurance and other regulated sectors, who have to explain a routing decision as well as make one.

> **Status: alpha (v0.1.0).** The scoring and decision records work today. Bayesian cold-start routing, hard limits and drift monitoring are planned. See [What works today](#what-works-today).

## Why not route on list price?

A cheap model that often fails can cost more than an expensive one that succeeds. LLM-RouteCard compares models on estimated **cost per successful result (CPSR)**:

```
CPSR = expected cost of the call / probability of success
```

The success probability comes from the pass rates you supply for each model, so the estimate is only as good as those rates.

## Installation

The package is not on PyPI yet. Install it from source:

```bash
git clone https://github.com/manoj6th-Sense/LLMROUTECARD.git
cd LLMROUTECARD
pip install -e .
```

## Quickstart

The prices, latencies and pass rates below are made up. Replace them with your own measurements.

```python
from scorecard import (
    AgentRole, Model, OperationalDomain, TaskContext, TaskPhase,
    create_default_scorecard,
)

models = [
    Model(
        name="large-model",
        input_price_per_1m=15.00,
        output_price_per_1m=30.00,
        avg_ttft_ms=750,   # time to first token
        avg_tbt_ms=12,     # time between tokens
        pass_at_1={"agentic_action": 0.94, "productivity": 0.85},
    ),
    Model(
        name="small-model",
        input_price_per_1m=0.30,
        output_price_per_1m=0.60,
        avg_ttft_ms=180,
        avg_tbt_ms=3,
        pass_at_1={"agentic_action": 0.42, "productivity": 0.58},
    ),
]

scorecard = create_default_scorecard(models)

task = TaskContext(
    task_id="TASK-001",
    prompt="Validate the portfolio default rate against policy limits.",
    agent_role=AgentRole.VERIFIER,
    phase=TaskPhase.VALIDATION,
    vertical=OperationalDomain.AGENTIC_ACTION,
    predicted_input_tokens=4500,
    predicted_output_tokens=1200,
)

chosen, snapshot = scorecard.route(task)

print(chosen)                      # large-model
print(snapshot.weights_used)       # how quality, cost and latency were weighted
print(snapshot.models_ranked)      # every model's score, by criterion
print(snapshot.estimated_cpsr)     # estimated cost per successful result
print(snapshot.override_triggered) # True if the decision needs a second look
```

LLM-RouteCard returns the name of the chosen model. Your own code makes the call to the provider.

## How it works

1. **Set the weights.** Quality, cost and latency weights are combined from templates for the agent's role, the task phase and the domain. Urgent tasks put more weight on latency. An emergency budget puts more weight on cost.
2. **Score the models.** Each criterion is scaled from 0 to 1 across the candidate models, then combined into one score.
3. **Pick the highest score.**
4. **Flag uncertain decisions.** A decision is flagged when the top two models score within 0.05 of each other, when the prompt looks ambiguous, or when model outputs you supply disagree. The flag does not change which model is chosen, so your code decides what to do next, such as asking a person.
5. **Record the decision.** Each `ScorecardSnapshot` holds the ranking, weights, flag and reason. Snapshots are kept in memory, so save them yourself if you need a lasting audit trail.

## What works today

| Capability | Status |
| :--- | :--- |
| Scoring on quality, cost and latency | Available |
| Weights by role, phase, domain, urgency and budget | Available |
| Decision snapshots with reasons | Available, in memory only |
| Flags for uncertain decisions | Available, advisory only |
| Beta-Binomial success estimates and a Pluto–Tasche-style upper failure bound | Available through `BayesianLDPTracker`, not yet used to rank models |
| Bayesian routing for models with little history | Planned |
| Hard limits on context window, latency and data residency | Planned |
| Drift monitoring | Planned |
| Tamper-evident, persistent audit log | Planned |
| Live provider integrations | Planned; the current example is simulated |

**Known limitations**

- The upper failure bound uses the zero-failure formula. It does not yet account for recorded failures, so do not rely on it once a model has failed.
- The `create_*_scorecard` functions currently route identically, because the weights set in their criteria are not applied. The domain you set in `TaskContext` does affect routing.

## Benchmark

`benchmarks/evaluation_protocol.py` compares the router with two simple strategies on synthetic tasks (5 runs of 1,000 tasks). It makes no model calls: pass rates, prices and latencies are assumed values.

| Strategy | Tasks sent to a sufficient model | Cost per sufficient task | Average latency |
| :--- | ---: | ---: | ---: |
| LLM-RouteCard | 32.2% | $0.18 | 12.7 s |
| Always the strongest model | 65.8% | $0.23 | 20.0 s |
| Always the cheapest model | 0.0% | n/a | 9.9 s |

A model counts as sufficient when its assumed pass rate for the task type is at least 80%.

With the current weights, the router is cheaper per sufficient task and faster than always using the strongest model, but it sends about half as many tasks to a sufficient model. **If quality matters most, do not use the default weights without tuning them.** Testing on real model outputs is the next priority.

To reproduce the table:

```bash
pip install scipy
python benchmarks/evaluation_protocol.py
```

## Examples and tests

```bash
python examples/01_quickstart_routing.py
python examples/02_synthetic_multi_agent_pipeline.py
python examples/03_bayesian_ldp_updating.py
python examples/04_real_providers_dispatch.py   # simulated dispatch, no API calls

pip install -e ".[dev]"
pytest tests/
```

## Roadmap

1. Use the Bayesian estimates when ranking models with little history
2. Enforce hard limits before scoring
3. Benchmark on real model outputs and publish the results
4. Add working provider integrations
5. Release on PyPI

## Documentation

- [Beginner's guide](docs/01_LAYMAN_GUIDE_HOW_TO_USE.md)
- [Architecture specification](docs/02_EXPERT_ARCHITECTURAL_SPECIFICATION.md)
- [FAQ](docs/03_COMPREHENSIVE_FAQ.md)

These documents and the paper describe the full intended design, including parts that are not built yet. Where they differ from this README, the README describes the current code.

## Paper

*Scorecard-Driven Dynamic Model Routing in Multi-Agent Pipelines: A Bayesian Risk Analytics Framework for Cost-Aware LLM Orchestration*, Manoj Nayak, 2026.

[SSRN](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7345220) · [Zenodo](https://doi.org/10.5281/zenodo.22080927) · [PDF](paper/Scorecard_Router_Paper.pdf)

The results table in the paper is not reproduced by the benchmark in this repository.

```bibtex
@article{nayak2026scorecard,
  title={Scorecard-Driven Dynamic Model Routing in Multi-Agent Pipelines: A Bayesian Risk Analytics Framework for Cost-Aware LLM Orchestration},
  author={Nayak, Manoj},
  journal={SSRN Electronic Journal},
  year={2026},
  doi={10.2139/ssrn.7345220},
  url={https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7345220}
}
```

## Contributing

Contributions are welcome, and the roadmap is a good place to start. See [CONTRIBUTING.md](CONTRIBUTING.md) for setup and pull request guidelines.

## Author

Manoj Nayak, [6th Sense](https://6th-sense.in) · [ORCID](https://orcid.org/0009-0008-5617-9755) · [LinkedIn](https://www.linkedin.com/in/manojnayak/) · manoj.nayak@6th-sense.in

## License

[MIT](LICENSE)
