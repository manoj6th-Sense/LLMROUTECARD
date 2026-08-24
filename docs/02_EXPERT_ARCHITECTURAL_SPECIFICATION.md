# Expert Architectural Specification: Scorecard Router Engine

**Author**: Manoj Nayak (`6th-Sense.in`)  
**Version**: 2.1.0 (Production / Basel-Compliant Architecture)  
**Academic Reference**: *Scorecard-Driven Dynamic Model Routing in Multi-Agent Pipelines: A Bayesian Risk Analytics Framework for Cost-Aware LLM Orchestration*

---

## 1. Executive Systems Topology

Scorecard Router is an auditable, multi-criteria decision-making (MCDM) and Bayesian routing engine designed for non-stationary, multi-agent AI topologies.

```
                              [ Incoming Task Context x in X ]
                                             │
                                             ▼
                      ┌─────────────────────────────────────────────┐
                      │      Deterministic Hard Override Gate       │
                      │  (Context Window, SLA Latency, Residency)   │
                      └─────────────────────────────────────────────┘
                                             │ Passes
                                             ▼
                                Sample Density Evaluation (N)
                                   ┌─────────┴─────────┐
                                   │                   │
                                N >= 30             N < 30
                                   │                   │
                                   ▼                   ▼
                   ┌────────────────────────┐  ┌─────────────────────────────────┐
                   │  Regime 1: ESF         │  │  Regime 2: LDP-BF               │
                   │  Empirical MCDM        │  │  Bayesian Beta-Binomial Updating│
                   │  (AHP/SAW Weighting)   │  │  Pluto–Tasche Bound Calibration │
                   └────────────────────────┘  └─────────────────────────────────┘
                                   │                   │
                                   └─────────┬─────────┘
                                             │
                                             ▼
                          ┌──────────────────────────────────────┐
                          │   Regret Margin Fallback Resolver    │
                          │     (Delta_regret < tau_regret)      │
                          └──────────────────────────────────────┘
                                             │
                                             ▼
                               [ Optimal Model Dispatched ]
                                             │
                                             ▼
                           ┌────────────────────────────────────┐
                           │    Immutable Audit Snapshot Log    │
                           │   (Basel IRB Compliance Ledger)    │
                           └────────────────────────────────────┘
```

---

## 2. Economic Formulation: Realized Cost vs. Nominal List Price

Static token price benchmarks (e.g., $\$ / \text{1M tokens}$) fail to capture execution dynamics in reasoning pipelines. Models exhibit up to $25\times$ verbosity variance and non-zero retry failure rates.

### Cost Per Successful Request (CPSR)
The objective function minimizes expected cost normalized by task success probability:

$$\text{CPSR}(m, x) = \frac{\mathbb{E}[C(m, x)]}{P(\text{Success} \mid x)} = \frac{p_{\text{in}} \cdot T_{\text{in}}(x) + p_{\text{out}} \cdot \mathbb{E}[T_{\text{out}}(m, x)]}{\theta_m(x)}$$

Where:
- $p_{\text{in}}, p_{\text{out}}$: Unit pricing per token.
- $T_{\text{in}}, T_{\text{out}}$: Prompt and generated completion token volumes.
- $\theta_m(x) \in [0, 1]$: Empirical success rate ($\text{Pass}@1$) for model $m$ on task domain $x$.

When a low-cost model exhibits high failure rates ($\theta_m < 0.5$), retry cascades induce **Cost Inversion**, making nominal commodity models more expensive in aggregate than frontier reasoners.

---

## 3. Dual-Regime Routing Mechanics

### 3.1 Regime 1: Empirical Scorecard Framework (ESF, $N \ge 30$)

When historical execution count $N \ge 30$, the router executes Simple Additive Weighting (SAW) over normalized criteria matrices:

$$S(m, x) = \sum_{k=1}^K w_k(x) \cdot \tilde{s}_k(m, x)$$

#### Dynamic Weight Synthesis
Weights are derived via multiplicative tensor contraction preserving convexity:

$$w_k(x) = \frac{\left( W_{\text{Role}}[r, k] \cdot W_{\text{Phase}}[p, k] \cdot W_{\text{Domain}}[d, k] \right)^{1/3}}{\sum_{j=1}^K \left( W_{\text{Role}}[r, j] \cdot W_{\text{Phase}}[p, j] \cdot W_{\text{Domain}}[d, j] \right)^{1/3}}$$

Subject to:
$$\sum_{k=1}^K w_k(x) = 1, \quad w_k(x) \ge 0 \quad \forall k$$

#### Analytic Hierarchy Process (AHP) Consistency
Pairwise comparison matrices $A = [a_{ij}]$ satisfy reciprocity $a_{ji} = 1/a_{ij}$. Consistency is verified via principal eigenvalue $\lambda_{\max}$:

$$CI = \frac{\lambda_{\max} - K}{K - 1}, \quad CR = \frac{CI}{RI} \le 0.10$$

### 3.2 Regime 2: Low Default Portfolio Bayesian Framework (LDP-BF, $N < 30$)

For newly integrated models with zero or sparse historical trials ($N < 30$), point-estimate failure metrics are statistically invalid. We apply the **Pluto & Tasche (2005)** conservative upper-bound failure rate under Basel IRB:

$$q_{\text{upper}}(m) = 1 - \delta^{\frac{1}{N_m + 1}}$$

Where $\delta = 0.05$ represents the $95\%$ statistical confidence threshold.

#### Beta-Binomial Updating
Prior belief $\theta_m \sim \text{Beta}(\alpha_0, \beta_0)$ updates with observed successes $s_m$ and failures $f_m$:

$$\theta_m \mid (s_m, f_m) \sim \text{Beta}(\alpha_0 + s_m, \beta_0 + f_m)$$

$$\mathbb{E}[\theta_m] = \frac{\alpha_0 + s_m}{\alpha_0 + \beta_0 + s_m + f_m}$$

When $N_m = 0$, vertical data-borrowing shrinkage interpolates global domain parameters:
$$\alpha_{\text{init}} = (1 - \lambda_{\text{shrink}}) \alpha_0 + \lambda_{\text{shrink}} \alpha_{\text{shared}}$$

---

## 4. Theoretical Theorems & Regret Guarantees

### Theorem 1 (Debreu–Glicksberg–Fan Nash Equilibrium)
In a multi-agent orchestration game where $M$ models compete for token dispatch across $T$ tasks under concave utility functions $U_i(m, x) = S(m, x) - \lambda \cdot \text{CPSR}(m, x)$, there exists a **pure-strategy Nash equilibrium** guaranteeing deterministic, non-oscillating routing schedules.

### Theorem 2 (Sublinear Bayesian Regret)
Let $R(T) = \sum_{t=1}^T \left( \max_{m^*} U(m^*, x_t) - U(m_t, x_t) \right)$. The dual-regime policy achieves sublinear cumulative regret:

$$R(T) \le \mathcal{O}\left( \sqrt{T \ln K} \right)$$

Guaranteeing asymptotic optimality as $T \to \infty$.

---

## 5. Concept Drift & Distribution Shift Monitoring

To detect silent provider prompt updates or model performance decay, the router computes symmetric Kullback-Leibler divergence over a sliding window $W_{\text{active}}$:

$$D_{\text{KL}}(P_t \parallel P_0) = \sum_{y \in \mathcal{Y}} P_t(y) \ln \left( \frac{P_t(y)}{P_0(y)} \right)$$

If $D_{\text{KL}} > \tau_{\text{drift}} = 0.15$, the model is quarantined, an alert is published to telemetry, and the model reverts to **Regime 2 (LDP-BF)** for recalibration.

---

## 6. Production Integration & Dispatch Pipeline

```python
from scorecard import (
    Scorecard, Model, TaskContext,
    AgentRole, TaskPhase, OperationalDomain,
    BayesianLDPTracker, create_agentic_scorecard
)

# 1. Initialize Tracker and Candidate Models
tracker = BayesianLDPTracker(alpha_0=2.0, beta_0=2.0, delta=0.05)
scorecard = create_agentic_scorecard(models, ldp_tracker=tracker)

# 2. Execute Routing Decision
chosen_model, snapshot = scorecard.route(task_context)

# 3. Telemetry Feedback Loop
success = execute_and_evaluate(chosen_model, task_context)
tracker.record_outcome(chosen_model, success=success)
```

---

## 7. Audit Snapshot Schema (Basel IRB Compliant)

```json
{
  "task_id": "SYNTH-AGENT-001",
  "timestamp": "2026-08-24T14:40:00Z",
  "regime": "ESF",
  "chosen_model": "Frontier-Reasoner-70B",
  "estimated_cpsr": 0.0482,
  "weights_used": {
    "quality": 0.739,
    "cost": 0.101,
    "latency": 0.160
  },
  "models_ranked": [
    ["Frontier-Reasoner-70B", 0.9979, {"quality": 0.9114, "cost": 0.4341, "latency": 0.5039}],
    ["Frontier-Max-Reasoner", 0.9388, {"quality": 1.0000, "cost": 0.0000, "latency": 0.0000}],
    ["Workhorse-General-32B", 0.8818, {"quality": 0.6457, "cost": 0.7536, "latency": 0.8031}]
  ],
  "override_triggered": false,
  "override_reason": null
}
```
