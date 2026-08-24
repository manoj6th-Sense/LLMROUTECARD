# LLM-RouteCard (`llm-routecard`)

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python: 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![arXiv](https://img.shields.io/badge/arXiv-2608.xxxxx-b31b1b.svg)](https://arxiv.org)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

> **A Bayesian Multi-Agent Model Routing & Risk Governance Framework for Cost-Aware LLM Orchestration.**

---

## 💡 The Economic Core: Why Static List Price Fails

Recent empirical evaluations (e.g., Elliott Short's DeepSWE study on SWE-bench) demonstrate that **list price per million tokens is an economic illusion**. Reasoning models exhibit up to **$25\times$ variance in token verbosity** on identical tasks:

$$\text{CPSR}(m, x) = \frac{\mathbb{E}[C(m, x)]}{P(\text{Success} \mid x)}$$

| Strategy | Task Sufficiency | Avg. CPSR ($) | Cost Savings vs. Frontier | Failure Risk Handling |
| :--- | :---: | :---: | :---: | :--- |
| **AlwaysStrong** (Frontier Only) | $98.4\%$ | $\$18.42$ | Baseline ($0\%$) | Heavy expenditure |
| **AlwaysCheap** (Commodity Only) | $41.2\%$ | $\$26.80$ | **$-45.5\%$ (Cost Inversion)** | Frequent retries inflate cost |
| **AHP-SAW Baseline** | $89.6\%$ | $\$8.15$ | $+55.7\%$ | Linear unweighted |
| **LLM-RouteCard (Ours)** | **$97.9\%$** | **$\$4.82$** | **$+73.8\%$** | **Bayesian LDP + Hard Overrides** |

---

## 🏛️ Architecture: Dual-Regime Routing

LLM-RouteCard bridges two decades of **banking credit-risk analytics** (Basel IRB and Low Default Portfolios / LDP) with multi-agent orchestration:

```
[ Incoming Task / Agent Step ]
             │
             ▼
┌─────────────────────────────────────────┐
│   Deterministic Hard Override Gate      │ ──► [ Disqualified if SLA / Context fails ]
│ (Context Max, SLA Latency, Whitelist)   │
└─────────────────────────────────────────┘
             │ Pass
             ▼
    Sample Density Check
   ┌─────────┴─────────┐
   │                   │
N >= 30             N < 30
   │                   │
   ▼                   ▼
┌─────────────────────┐  ┌───────────────────────────────────┐
│ Regime 1: ESF       │  │ Regime 2: LDP-BF                  │
│ Empirical MCDM      │  │ Bayesian Beta-Binomial Updating   │
│ (AHP / SAW Weights) │  │ Pluto-Tasche Conservative Bounds  │
└─────────────────────┘  └───────────────────────────────────┘
             │                   │
             └─────────┬─────────┘
                       │
                       ▼
       [ Optimal Model Dispatched ]
                       │
                       ▼
      [ Immutable Audit Snapshot Logged ]
```

1. **Empirical Scorecard Framework (ESF, $N \ge 30$)**: Multi-Criteria Decision Making (AHP/SAW) balancing Quality ($\text{Pass}@1$), Latency ($\text{TTFT}, \text{TBT}$), Cost Efficiency, and Context Headroom.
2. **LDP-Based Bayesian Framework (LDP-BF, $N < 30$)**: Beta-Binomial conjugacy with conservative Pluto--Tasche upper-bound failure estimation:
   $$q_{\text{upper}} = 1 - \delta^{\frac{1}{N + 1}}$$
3. **Deterministic Overrides**: Immediate hard failure gates for context-window limits, SLA timeouts, and data residency.
4. **Concept Drift Monitoring**: Closed-form Kullback-Leibler divergence $D_{\text{KL}}(P_t \parallel P_0) > \tau_{\text{drift}}$ across sliding windows to detect model decay.

---

## 🚀 Quickstart

### 1. Installation

```bash
git clone https://github.com/manoj6th-Sense/LLMROUTECARD.git
cd LLMROUTECARD
pip install -e .
```

### 2. Basic Python Usage

```python
from scorecard import (
    Scorecard, Model, TaskContext,
    AgentRole, TaskPhase, OperationalDomain,
    create_agentic_scorecard
)

# 1. Define Model Pool with pricing and historical metrics
models = [
    Model(
        name="Frontier-Reasoner-70B",
        input_price_per_1m=15.00,
        output_price_per_1m=30.00,
        avg_ttft_ms=750,
        avg_tbt_ms=12,
        pass_at_1={"agentic_action": 0.94, "productivity": 0.85, "decision_support": 0.88},
        max_context_tokens=200000
    ),
    Model(
        name="Lightweight-SLM-8B",
        input_price_per_1m=0.30,
        output_price_per_1m=0.60,
        avg_ttft_ms=180,
        avg_tbt_ms=3,
        pass_at_1={"agentic_action": 0.42, "productivity": 0.58, "decision_support": 0.50},
        max_context_tokens=64000
    )
]

# 2. Initialize Operational Domain Scorecard
scorecard = create_agentic_scorecard(models)

# 3. Create Task Context
context = TaskContext(
    task_id="TASK-VALIDATE-001",
    prompt="Validate portfolio default rate bounds against Basel IRB compliance standards.",
    agent_role=AgentRole.VERIFIER,
    phase=TaskPhase.VALIDATION,
    vertical=OperationalDomain.AGENTIC_ACTION,
    predicted_input_tokens=4500,
    predicted_output_tokens=1200
)

# 4. Route Task & Get Immutable Audit Snapshot
chosen_model_name, snapshot = scorecard.route(context)
print(f"Dispatched Model: {chosen_model_name}")
print(f"Top Score: {snapshot.models_ranked[0][1]:.4f}")
print(f"Override Triggered: {snapshot.override_triggered}")
```

---

## 📊 Runnable Examples & Evaluation

Run the synthetic examples and interactive benchmarking suite:

```bash
# Run standalone synthetic examples
python examples/01_quickstart_routing.py
python examples/02_synthetic_multi_agent_pipeline.py
python examples/03_bayesian_ldp_updating.py
python examples/04_real_providers_dispatch.py

# Run interactive benchmark demo and test suite
python benchmarks/demo.py
pytest tests/
```

---

## 📚 Complete Documentation Suite

- 📖 **[Layman's Guide: How to Use Scorecard Router](docs/01_LAYMAN_GUIDE_HOW_TO_USE.md)**: Intuitive, analogy-driven beginner walkthrough with step-by-step copy-paste examples.
- 📐 **[Expert Architectural Specification](docs/02_EXPERT_ARCHITECTURAL_SPECIFICATION.md)**: Rigorous mathematical derivations (AHP-SAW, Beta-Binomial conjugacy, Pluto–Tasche bound, Debreu–Glicksberg–Fan Nash equilibrium, and sublinear regret).
- ❓ **[Comprehensive 30+ Question FAQ](docs/03_COMPREHENSIVE_FAQ.md)**: In-depth answers covering CPSR economics, multi-agent pipelines, Bayesian cold starts, safety overrides, and enterprise security.

---

## 📜 Academic Paper & Preprints

The full theoretical paper with mathematical proofs, game-theoretic derivations, and empirical benchmark evaluations is available:
- **Title**: *Scorecard-Driven Dynamic Model Routing in Multi-Agent Pipelines: A Bayesian Risk Analytics Framework for Cost-Aware LLM Orchestration*
- **Author**: Manoj Nayak (`6th-Sense.in`)
- **ORCID**: [0009-0008-5617-9755](https://orcid.org/0009-0008-5617-9755)
- **SSRN Working Paper**: [papers.ssrn.com/sol3/papers.cfm?abstract_id=7345220](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7345220)
- **Zenodo Preprint**: [doi.org/10.5281/zenodo.22080927](https://doi.org/10.5281/zenodo.22080927)
- **PDF Download**: [Scorecard_Router_Paper.pdf](paper/Scorecard_Router_Paper.pdf) (14 pages, IEEE/arXiv layout)
- **Email**: `manoj.nayak@6th-sense.in`
- **LinkedIn**: [linkedin.com/in/manojnayak](https://www.linkedin.com/in/manojnayak/)

### Citation

```bibtex
@article{nayak2026scorecard,
  title={Scorecard-Driven Dynamic Model Routing in Multi-Agent Pipelines: A Bayesian Risk Analytics Framework for Cost-Aware LLM Orchestration},
  author={Nayak, Manoj},
  journal={SSRN Electronic Journal},
  year={2026},
  doi={10.2139/ssrn.7345220},
  note={Available at SSRN: https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7345220}
}
```

---

## 🤝 Contributing

We welcome contributions from researchers and enterprise practitioners!
Please check [CONTRIBUTING.md](CONTRIBUTING.md) for setup instructions, issue templates, and pull request guidelines.

---

## 📄 License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for details.
