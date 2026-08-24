# Comprehensive FAQ: Scorecard Router

> **Frequently Asked Questions** across business ROI, economic formulation, Bayesian statistics, multi-agent orchestration, enterprise compliance, and production deployment.

---

## 📑 Table of Contents
1. [Foundations & CPSR Economics](#1-foundations--cpsr-economics)
2. [Multi-Agent Orchestration & Workflow Mechanics](#2-multi-agent-orchestration--workflow-mechanics)
3. [Bayesian Mechanics & Low Default Portfolios (LDP)](#3-bayesian-mechanics--low-default-portfolios-ldp)
4. [Safety, Overrides, & Guardrails](#4-safety-overrides--guardrails)
5. [Enterprise Security, Privacy, & Audit Trails](#5-enterprise-security-privacy--audit-trails)
6. [Production Deployment (OpenRouter, Bedrock, LiteLLM)](#6-production-deployment-openrouter-bedrock-litellm)

---

## 1. Foundations & CPSR Economics

### Q1.1: What is "Cost Per Successful Run" (CPSR) and why does list price fail?
**Answer**: List price ($\$ / \text{1M tokens}$) only measures the cost of generating raw tokens, ignoring whether the model actually completed the task correctly. Reasoning models have up to $25\times$ variance in token verbosity, and weaker models fail often, triggering expensive multi-agent retry loops.  
CPSR explicitly captures total expenditure normalized by success probability:
$$\text{CPSR}(m, x) = \frac{\mathbb{E}[\text{Total Token Cost}]}{P(\text{Success} \mid x)}$$

### Q1.2: What is "Cost Inversion"?
**Answer**: Cost Inversion occurs when a cheaper model ends up costing **more money overall** than an expensive frontier model. For example, a $\$0.20$ model that fails $3\times$ and consumes $10,000$ verbose retry tokens costs more than a single $\$3.00$ run from a frontier model that succeeds on the first attempt.

### Q1.3: How does Scorecard Router compare to simple embedding-based routers like RouteLLM?
**Answer**: Simple prompt routers (like RouteLLM or RouterBench) treat routing as a black-box binary classification problem (Cheap vs. Strong) based on prompt similarity. They cannot handle:
1. Multi-agent role dynamics (Researcher vs. Verifier).
2. Dynamic SLA latency constraints.
3. Multi-criteria tradeoffs (Quality, Cost, Speed, Context Headroom).
4. Basel-style regulatory compliance and immutable audit logging.

### Q1.4: How much money does Scorecard Router save in practice?
**Answer**: In our 10,000-run empirical evaluation across multi-agent pipelines, Scorecard Router achieved **$73.8\%$ cost reduction** compared to an Always-Frontier baseline while maintaining **$97.9\%$ task sufficiency** (within $0.5\%$ of frontier quality).

---

## 2. Multi-Agent Orchestration & Workflow Mechanics

### Q2.1: How do agent roles affect routing weights?
**Answer**: Different agent steps have vastly different risk profiles:
- **`RESEARCHER`**: Focuses on high-throughput exploration and fast retrieval. Latency and cost weights are elevated.
- **`SYNTHESIZER`**: Balances intermediate drafting with cost efficiency.
- **`VERIFIER`**: Quality is paramount ($70\%+$ weight). Cost is deprioritized because a bug or bad verification creates compounding downstream pipeline failure.

### Q2.2: How does the router prevent thrashing between models in multi-turn agents?
**Answer**: By Theorem 1 (Debreu–Glicksberg–Fan Pure-Strategy Nash Equilibrium), utility functions are concave and deterministic given task context $x$. In multi-turn sessions, the router incorporates session memory state to avoid unnecessary model context switching.

### Q2.3: Can users define their own custom evaluation criteria?
**Answer**: Yes! The `Criterion` dataclass allows adding arbitrary scoring functions (e.g., custom security checkers, JSON schema adherence, cache hit probability):
```python
custom_crit = Criterion("cache_affinity", weight=0.15, scorer=lambda m, c: check_cache(m, c), higher_is_better=True)
scorecard = Scorecard(models, [quality_crit, cost_crit, custom_crit])
```

---

## 3. Bayesian Mechanics & Low Default Portfolios (LDP)

### Q3.1: What is the "Cold Start" problem in model routing?
**Answer**: When a new model is released (e.g., a newly fine-tuned open-source model), it has zero historical production runs ($N = 0$). Naive routers either assume $0\%$ failure rate (risky) or require expensive warmup runs on thousands of queries.

### Q3.2: How does Pluto–Tasche (2005) solve the cold start problem?
**Answer**: Originating in Basel IRB banking regulations for Low Default Portfolios, the Pluto–Tasche bound calculates a conservative upper-bound failure rate at $95\%$ confidence ($\delta = 0.05$):
$$q_{\text{upper}} = 1 - \delta^{\frac{1}{N + 1}}$$
- At $N = 0$: $q_{\text{upper}} = 95.0\%$ (prevents critical task routing).
- At $N = 10$: $q_{\text{upper}} = 23.8\%$.
- At $N = 30$: $q_{\text{upper}} = 9.2\%$ $\to$ Safely graduates to Regime 1 (ESF).

### Q3.3: What is Beta-Binomial conjugacy?
**Answer**: Under Beta-Binomial conjugacy, our prior belief about success probability $\theta \sim \text{Beta}(\alpha_0, \beta_0)$ updates in closed form with observed successes $s$ and failures $f$:
$$\mathbb{E}[\theta_{\text{post}}] = \frac{\alpha_0 + s}{\alpha_0 + \beta_0 + s + f}$$
No expensive Markov Chain Monte Carlo (MCMC) sampling is needed, allowing microsecond routing decisions.

---

## 4. Safety, Overrides, & Guardrails

### Q4.1: What are Deterministic Hard Overrides?
**Answer**: Hard overrides are deterministic boolean gates that disqualify candidate models before scoring:
1. **Context Window Overflow**: Disqualified if prompt tokens $>$ model context capacity.
2. **SLA Timeout**: Disqualified if estimated latency exceeds maximum permissible latency.
3. **Data Residency / Compliance**: Disqualified if model provider region violates sovereignty policies.

### Q4.2: What is the Regret Margin Fallback?
**Answer**: If the top two models have composite scores within $\Delta_{\text{regret}} < 0.05$, the choice is statistically indistinguishable. The router triggers a deterministic tie-break fallback (e.g., defaulting to the model with higher verification confidence or lower latency variance).

### Q4.3: How does Concept Drift detection work?
**Answer**: The router computes the Kullback-Leibler divergence $D_{\text{KL}}(P_t \parallel P_0)$ over a sliding window. If $D_{\text{KL}} > 0.15$, an alert is triggered, and the degraded model is automatically demoted back to Regime 2 (LDP-BF).

---

## 5. Enterprise Security, Privacy, & Audit Trails

### Q5.1: Does Scorecard Router send user prompts to any external analytics server?
**Answer**: **No.** Scorecard Router is a lightweight, zero-dependency, open-source Python library. All calculations (AHP matrix multiplication, Bayesian updates, normalization) run locally in-memory within your secure infrastructure.

### Q5.2: What is included in the immutable audit snapshot?
**Answer**: Every call to `.route()` produces a `ScorecardSnapshot` containing:
- `task_id` and ISO timestamp.
- Exact model rankings and normalized sub-criteria breakdown.
- Dynamic AHP weights applied.
- Active regime (`ESF` vs. `LDP-BF`).
- Override triggers and explanations.

---

## 6. Production Deployment (OpenRouter, Bedrock, LiteLLM)

### Q6.1: How do I route between OpenRouter, AWS Bedrock, and Azure OpenAI simultaneously?
**Answer**: Simply configure each candidate model with its provider prefix (e.g., `openrouter/deepseek/deepseek-r1` or `bedrock/anthropic.claude-3-5-sonnet`) as shown in [`examples/04_real_providers_dispatch.py`](../examples/04_real_providers_dispatch.py).

### Q6.2: What is the computational latency overhead of Scorecard Router?
**Answer**: Because all mathematical formulations (SAW scoring, Pluto-Tasche, Beta-Binomial updates) have closed-form analytical solutions, decision latency is **under 1 millisecond** ($\approx 0.15 \text{ ms}$ per decision), introducing zero noticeable overhead to LLM generation calls.

### Q6.3: Can I run this in Docker or Kubernetes?
**Answer**: Yes. The package has zero heavy dependencies (only standard Python and `numpy`). It can be bundled into any FastAPI / LiteLLM proxy microservice or Kubernetes ingress sidecar.
