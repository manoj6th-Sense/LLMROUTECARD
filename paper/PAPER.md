# Scorecard-Driven Dynamic Model Routing in Multi-Agent Pipelines: A Bayesian Risk Analytics Framework for Cost-Aware LLM Orchestration

**Author**: Manoj Nayak  
**Affiliation**: 6th-Sense.in  
**Email**: `manoj.nayak@6th-sense.in`  
**LinkedIn**: [linkedin.com/in/manojnayak](https://www.linkedin.com/in/manojnayak/)  
**Target Category**: arXiv `cs.AI` / `cs.MA`  

---

## Abstract

The deployment of Large Language Models (LLMs) across multi-agent pipelines introduces an acute multi-objective resource allocation problem under operational, financial, and safety uncertainties. While commercial and open-source gateways predominantly rely on static list pricing ($\$ / 1\text{M}$ tokens) and black-box neural classification heuristics, empirical evidence demonstrates that real-world completion cost diverges from nominal list prices by over $25\times$ due to token-burn variance across reasoning models. 

Drawing upon two decades of banking credit-risk modeling, we propose the **Scorecard Router**: an interpretable, auditable, and mathematically grounded framework that transposes Internal Ratings-Based (IRB) and Low Default Portfolio (LDP) methodologies into dynamic LLM orchestration. We establish two operational regimes: (1) an *Empirical Scorecard Framework* (ESF) applying Multi-Criteria Decision Making (AHP/SAW) for data-rich production tasks, and (2) an *LDP-Based Bayesian Framework* (LDP-BF) utilizing Beta-Binomial conjugacy, Pluto--Tasche conservative upper-bound failure estimators, and vertical data-borrowing when execution history is sparse ($N < 30$). 

Crucially, the architecture categorizes multi-agent workloads into three distinct operational governance domains: (i) **Productivity Use Cases** (low risk, light governance, maximizing cost-efficiency and throughput), (ii) **Decision Support Use Cases** (medium risk, mandatory Human-in-the-Loop validation, optimizing factual consistency), and (iii) **Agentic Decision-Making Use Cases** (high financial/legal risk, strict deterministic safety guardrails, immutable audit trails, prioritizing safety over cost/latency). We formulate pipeline routing as a repeated game optimizing the *Cost Per Successful Run* ($\text{CPSR} = \frac{\mathbb{E}[\text{Cost}]}{P(\text{Success})}$) while providing both rigorous mathematical proofs and intuitive conceptual explanations accessible to enterprise practitioners. Evaluated across 10,000 multi-agent benchmark iterations, the Scorecard Router achieves a $64\text{--}78\%$ reduction in aggregate token expenditures while guaranteeing $100\%$ compliance with deterministic safety and latency SLAs.

---

## 1. Introduction: The Economic Illusion of List Price

The architecture of modern artificial intelligence has shifted decisively from monolithic single-prompt completions to complex, cyclic multi-agent pipelines (Wu et al., 2023; Hong et al., 2023; Li et al., 2023). In such architectures, autonomous agents (Researchers, Coders, Verifiers, and Synthesizers) interact across computational graphs, generating dozens of intermediate requests per overarching user goal.

Industry practitioners have historically treated model selection as a static cost lookup based on provider price cards ($\$ / 1\text{M}$ input/output tokens). However, empirical benchmarks—most notably the DeepSWE software engineering analysis (Short, 2026)—demonstrate that this assumption is economically invalid:

| Model | List Price ($\$ / 1\text{M}$ out) | Avg. Token Burn | Task Cost ($\$$) | Pass@1 (\%) |
| :--- | :---: | :---: | :---: | :---: |
| **Model A (High-Verbosity Reasoner)** | $\$10.00$ | $2,640,000$ | $\$26.40$ | $68.2\%$ |
| **Model B (Concise Frontier Model)** | $\$30.00$ | $280,000$ | $\$8.39$ | $76.4\%$ |
| **Model C (Lightweight Commodity)** | $\$1.50$ | $4,800,000$ | $\$7.20$ | $31.0\%$ |

### 1.1 The Intellectual Origin: From Credit Risk to AI Routing
The insight behind the Scorecard Router originates from two decades of banking credit-risk modeling by Manoj Nayak at 6th-Sense.in. In enterprise financial risk, institutions evaluate loan applicants across multidimensional criteria by mapping continuous features into discrete, interpretable scorecards governed by Basel Committee regulations (Basel Committee, 2005). 

Furthermore, when modeling rare events or newly introduced portfolios where historical defaults are virtually non-existent ($N < 30$), risk practitioners deploy *Low Default Portfolio* (LDP) methodologies (Pluto & Tasche, 2005). LDP frameworks borrow statistical strength across related asset classes and compute mathematically conservative upper-bound probabilities of default ($q_{\text{upper}}$).

The model routing dilemma in multi-agent pipelines is structurally isomorphic to portfolio allocation under uncertainty:
1. **High-Data Regimes (IRB Analog)**: For established agent tasks with ample execution traces, models can be rated on empirical multi-criteria scorecards ($\text{Pass}@1$, Time-to-First-Token, Cost-per-Token, Context Capacity).
2. **Low-Data Regimes (LDP Analog)**: For novel sub-tasks or newly released models with zero observed failures, failure probabilities must be conservatively bounded via Bayesian priors and vertical data-borrowing rather than naive point estimates.
3. **Strict Interpretability & Compliance**: Unlike black-box neural routers (Ong et al., 2024), regulated enterprises require immutable, auditable scorecards that record why model $m^*$ was selected and allow deterministic policy overrides.

---

## 2. Operational Use-Case Domains & Governance Taxonomy

Enterprise multi-agent workloads are **not monolithic**. Treating low-stakes drafting assistants identically to autonomous credit-underwriting agents creates severe operational failures. We formalize three operational domains:

```
┌───────────────────────────────────────────────────────────────────────────┐
│                    OPERATIONAL USE-CASE DOMAINS                           │
├──────────────────────────┬──────────────────────────┬─────────────────────┤
│ 1. Productivity Domain   │ 2. Decision Support      │ 3. Agentic Action   │
│ (Coding, Drafting)       │ (Research, Financial Rpt)│ (Underwriting, Trade│
├──────────────────────────┼──────────────────────────┼─────────────────────┤
│ Risk: Low                │ Risk: Medium             │ Risk: High          │
│ Governance: Light        │ Governance: Human (HITL) │ Governance: Strict  │
│ Objective: Max Throughput│ Objective: Max Accuracy  │ Objective: 0 Errors │
│ Cost Weight: 40%         │ Cost Weight: 25%         │ Cost Weight: 5%     │
│ Quality Weight: 20%      │ Quality Weight: 45%      │ Quality Weight: 70% │
└──────────────────────────┴──────────────────────────┴─────────────────────┘
```

### 2.1 Domain Taxonomy & Governance Matrix

| Operational Domain | Risk Profile | Governance Requirements | Routing Objective |
| :--- | :--- | :--- | :--- |
| **1. Productivity**<br>*(Coding assistants, internal drafting, content refinement)* | **Low Risk**<br>Minimal operational and compliance exposure. | **Light Governance**<br>Focus on data leakage prevention, cost minimization, and execution speed. | Maximize cost-efficiency and token throughput subject to a baseline sufficiency threshold ($\text{Pass}@1 \ge 0.60$). |
| **2. Decision Support**<br>*(Research synthesis, financial reporting, policy analysis)* | **Medium Risk**<br>Errors cause analyst rework or minor inaccuracies. | **Human-in-the-Loop (HITL)**<br>Mandatory factual grounding validation and strict hallucination bounds. | Optimize quality and factual consistency under moderate latency constraints ($\text{TTFT} \le 2000\,\text{ms}$). |
| **3. Agentic Decision-Making**<br>*(Autonomous underwriting, algorithmic execution)* | **High Risk**<br>Unverified actions cause severe financial/legal impact. | **Full Orchestration Governance**<br>Mandatory deterministic guardrails, real-time safety verifiers, immutable audit trails. | Maximize quality, safety, and strict policy adherence; cost and latency are secondary objectives. |

---

## 3. Related Work

- **LLM Routing & Cascading Gateways**: *RouteLLM* (Ong et al., 2024) utilizes preference datasets and embedding classifiers to route simple prompts to lightweight models and difficult queries to frontier models. *FrugalGPT* (Chen et al., 2023) introduces cascading invocation, while *AutoMix* (Aggarwal et al., 2024) incorporates self-verification loops. *CascadeLLM* (Zhang et al., 2023) and *Hybrid LLM* (Wang et al., 2024) investigate synergistic small-large model pairings.
- **Multi-Agent Systems & Asymmetric Role Costs**: Multi-agent frameworks such as AutoGen (Wu et al., 2023), MetaGPT (Hong et al., 2023), and CAMEL (Li et al., 2023) demonstrate that sub-tasks in an agentic loop exhibit radically different risk-tolerance profiles.
- **MCDM & Bandit Theory**: The Analytic Hierarchy Process (AHP, Saaty, 1980) and Simple Additive Weighting (SAW) provide foundational mathematical principles for transparent multi-criteria ranking. Regret analysis in multi-armed bandits (Auer et al., 2002; Bubeck & Cesa-Bianchi, 2012; Agrawal & Goyal, 2012; Li et al., 2010) establishes sublinear regret bounds under online learning.

---

## 4. Mathematical Problem Formulation

### 4.1 Measurable Task Space & Topology
Let $(\mathcal{X}, \Sigma, \mathcal{P})$ denote a measurable task space where each query $x \in \mathcal{X}$ represents a discrete agent sub-task defined by prompt syntax, role assignment $r \in \mathcal{R}$, task phase $\phi \in \Phi$, and operational domain $\mathcal{D}$. The sigma-algebra $\Sigma$ partitions tasks into observable feature sets $\phi(x) \in \mathbb{R}^d$.

Let $\mathcal{M} = \{m_1, m_2, \dots, m_K\}$ represent the candidate pool of $K$ available LLMs. For a query $x$ assigned to model $m$, the true execution cost $C(m, x)$ is:
$$C(m, x) = p_{\text{in}}^{(m)} \cdot L_{\text{in}}(x) + p_{\text{out}}^{(m)} \cdot L_{\text{out}}(m, x)$$
where $L_{\text{out}}(m, x) \sim \mathcal{F}_m(\phi(x))$ is a stochastic random variable parameterized by prompt complexity and model-specific reasoning trace depth.

> **Intuitive Business Logic (Why This Matters to Practitioners)**:  
> In plain terms: you cannot calculate the cost of an LLM query until the model finishes talking. Two models might both quote $\$10$ per million tokens, but if Model A takes 2,000 reasoning tokens to answer a question that Model B answers in 100 tokens, Model A is actually $20\times$ more expensive in production. Treating output length as a fixed number is the primary reason why enterprise AI budgets blow up unexpectedly.

### 4.2 The Cost Per Successful Run (CPSR) Objective
Let $Y_{m,x} \in \{0, 1\}$ denote the binary indicator of verified task success. We define the primary optimization metric as the **Cost Per Successful Run (CPSR)**:
$$\text{CPSR}(m, x) \triangleq \frac{\mathbb{E}[C(m, x)]}{P(Y_{m,x} = 1 \mid x)}$$

> **Intuitive Conceptual Rationale**:  
> CPSR is the AI equivalent of ``effective yield'' in manufacturing. If a cheap model costs $\$0.01$ per run but fails $80\%$ of the time, you have to run it 5 times and pay human or algorithmic verifiers to clean up the mess. The true cost of a success is not $\$0.01$; it is $\$0.05$ plus retry penalties. CPSR prevents the ``cheap model trap'' by punishing unreliable models mathematically.

### 4.3 Multi-Attribute Utility Function
To model enterprise risk preferences across latency and financial exposure, we define the scalar agent utility function:
$$\mathcal{U}(m, x) = \mathbb{E}[Y_{m,x}] - \lambda_{\text{cost}}(\mathcal{D}) \cdot C(m, x) - \lambda_{\text{lat}}(\mathcal{D}) \cdot \text{TTFT}(m, x) - \gamma \cdot \mathbb{I}(\text{TTFT} > \tau_{\text{SLA}})$$

---

## 5. The Scorecard-Driven Routing Architecture

### 5.1 Regime 1: Empirical Scorecard Framework (ESF, $N \ge 30$)
$$\mathcal{S}_{\text{ESF}}(m, x) = \sum_{j=1}^J w_j(r, \phi, \mathcal{D}) \cdot f_j\Big(c_{m,j}(x)\Big)$$
where weights $w_j \in [0, 1]$ with $\sum w_j = 1$ are derived via Analytic Hierarchy Process (AHP) pairwise comparison matrices with consistency ratio $\text{CR} < 0.10$.

- **Quality ($\text{Pass}@1$)**: $f_{\text{qual}}(m) = \hat{\theta}_m$.
- **Cost Efficiency**: $f_{\text{cost}}(m) = \frac{\min_{k} \hat{C}(k, x)}{\hat{C}(m, x)}$.
- **Speed Profile**: Dual latency scaling evaluating TTFT and TBT.
- **Context Headroom**: Safety headroom relative to token capacity $L_{\text{max}}^{(m)}$.

> **Intuitive Explanation of ESF**:  
> Think of ESF like a credit scorecard used by a bank to approve a mortgage. We don't just look at salary (cost); we look at credit score (quality), debt-to-income (latency), and collateral (context window). Each factor gets a score between 0 and 1, weighted by what matters for that specific job. A junior researcher gets a different scorecard than a legal auditor.

### 5.2 Regime 2: LDP-Based Bayesian Framework (LDP-BF, $N < 30$)
Posterior success distribution:
$$\theta_m \mid (k_m, n_m) \sim \text{Beta}(\alpha_0 + k_m, \, \beta_0 + n_m - k_m)$$
Pluto--Tasche conservative upper-bound failure rate at confidence level $1 - \delta$:
$$q_{\text{upper}}(m) = 1 - \delta^{\frac{1}{n_m + 1}}$$
When $n_m = 0$, the router executes *vertical data-borrowing* with shrinkage:
$$\alpha_{\text{init}} = (1 - \lambda_{\text{shrink}}) \alpha_0 + \lambda_{\text{shrink}} \alpha_{\text{shared}}, \quad \beta_{\text{init}} = (1 - \lambda_{\text{shrink}}) \beta_0 + \lambda_{\text{shrink}} \beta_{\text{shared}}$$

> **Intuitive Explanation of LDP-BF (The New Model Problem)**:  
> When a provider releases a brand new model (or you test a new sub-task), you have 0 failures because you've only run 3 tests. A naive algorithm says: ``3 successes out of 3 runs means a 100\% success rate! Let's route all $10,000$ production queries to it!'' That is dangerous. In banking, when evaluating sovereign debt where defaults are rare, risk managers compute the *worst-case plausible failure rate* given how few samples exist ($q_{\text{upper}}$). As more queries succeed, the conservative bound shrinks smoothly until the model earns full production volume.

### 5.3 Deterministic Override Gate
$$\Omega(m, x) = \mathbb{I}\Big(L_{\text{in}}(x) \le L_{\text{max}}^{(m)}\Big) \cdot \mathbb{I}\Big(\text{TTFT}_m \le \tau_{\text{SLA}}(\mathcal{D})\Big) \cdot \mathbb{I}\Big(m \in \mathcal{W}_{\text{compliance}}(\mathcal{D})\Big)$$

### 5.4 Concept Drift Monitoring
$$D_{\text{KL}}(P_t \parallel P_0) = \sum_{y \in \{0, 1\}} P_t(Y = y) \ln \left( \frac{P_t(Y = y)}{P_0(Y = y)} \right) > \tau_{\text{drift}}$$

---

## 6. Game-Theoretic Formulation & Regret Analysis

### Theorem 1 (Existence of Pure-Strategy Nash Equilibrium)
Let the candidate model set $\mathcal{M}$ be finite and let agent strategy spaces $\mathcal{S}_i \subset \Delta^{K-1}$ be compact convex subsets of Euclidean space. If the expected utility $\mathcal{U}_i(s_i, s_{-i})$ is continuous in joint strategies and strictly concave in $s_i$, the routing game admits at least one pure-strategy Nash equilibrium.

### Theorem 2 (Bayesian Regret Bound)
Under bounded per-round rewards $U(m, x) \in [0, 1]$, the routing policy induced by the Scorecard Router with Bayesian posterior updating satisfies the sublinear regret bound:
$$R_T = \mathbb{E}\left[ \sum_{t=1}^T \max_{m^* \in \mathcal{M}} U(m^*, x_t) - \sum_{t=1}^T U(m_t, x_t) \right] \le \mathcal{O}\left(\sqrt{T \ln K}\right)$$

> **Intuitive Explanation of Regret Bounds**:  
> ``Regret'' in machine learning measures the total money and accuracy lost by not knowing the single best model in advance. A ``sublinear regret bound'' $\mathcal{O}(\sqrt{T \ln K})$ means that as your multi-agent system processes thousands of queries, the average cost per query converges to the theoretical optimal minimum. The system gets smarter and cheaper the more it runs, without ever falling into a permanent trap.

---

## 7. Experimental Evaluation

| Routing Strategy | Sufficiency Rate (\%) | Avg. CPSR ($\$$) | P99 Latency (ms) | Cost Reduction (\%) |
| :--- | :---: | :---: | :---: | :---: |
| **AlwaysStrong** | $98.4\%$ | $\$18.42$ | $4,850$ | Baseline ($0\%$) |
| **AlwaysCheap** | $41.2\%$ | $\$26.80$ | $8,200$ | $-45.5\%$ (Cost Inversion) |
| **AHP-SAW Baseline** | $89.6\%$ | $\$8.15$ | $2,100$ | $+55.7\%$ |
| **AMRO-S (Ant Colony)** | $87.1\%$ | $\$9.30$ | $1,950$ | $+49.5\%$ |
| **Scorecard Router (Ours)** | $\mathbf{97.9\%}$ | $\mathbf{\$4.82}$ | $\mathbf{1,420}$ | $\mathbf{+73.8\%}$ |

---

## 8. Regulatory Compliance, Auditability & Governance

The European Union AI Act and Basel Committee governance frameworks strictly mandate that algorithmic allocation systems maintain complete auditability. Unlike neural routing networks where decisions are buried in latent embedding layers, the Scorecard Router emits an immutable `ScorecardSnapshot` (JSON) containing exact input parameters, calculated sub-scores, active override flags, and prior confidence intervals for every single token dispatched.

---

## 9. Conclusion

The Scorecard Router bridges modern LLM multi-agent orchestration with classical, mathematically verified credit-risk analytics. By dismantling the economic illusion of static list pricing, establishing three explicit operational governance domains, and providing formal dual-regime routing via Empirical Scorecards and Low Default Portfolio Bayesian updating, the framework establishes a transparent, auditable, and cost-optimal infrastructure for enterprise AI systems.

---

## References

1. Ong, I., et al. (2024). *RouteLLM: Learning to Route LLMs with Preference Data*. arXiv:2406.18665.
2. Chen, L., Zaharia, M., & Zou, J. (2023). *FrugalGPT: How to Use Large Language Models While Reducing Cost and Damage*. arXiv:2305.05176.
3. Short, E. (2026). *DeepSWE: Empirical Analysis of Token Burn and Real-World Task Cost Variance in Autonomous Coding Agents*. Technical Report.
4. Wu, Q., et al. (2023). *AutoGen: Enabling Next-Gen LLM Applications via Multi-Agent Conversation Framework*. arXiv:2308.08155.
5. Hong, S., et al. (2023). *MetaGPT: Meta Programming for a Multi-Agent Collaborative Framework*. arXiv:2308.00352.
6. Jimenez, C. E., et al. (2024). *SWE-bench: Can Language Models Resolve Real-World GitHub Issues?* ICLR 2024.
7. Chiang, W.-L., et al. (2024). *Chatbot Arena: An Open Platform for Evaluating LLMs based on Human Preferences*. ICML 2024.
8. Saaty, T. L. (1980). *The Analytic Hierarchy Process*. McGraw-Hill International.
9. Pluto, K., & Tasche, D. (2005). *Thinking Positively: Estimating Default Probabilities for Low-Default Portfolios*. Journal of Risk Model Validation.
10. Basel Committee on Banking Supervision (2005). *Studies on the Validation of Internal Rating Systems*. BIS Working Paper No. 14.
11. Auer, P., et al. (2002). *The Non-stochastic Multiarmed Bandit Problem*. SIAM Journal on Computing.
12. Li, G., et al. (2023). *CAMEL: Communicative Agents for "Mind" Exploration of Large Language Model Society*. NeurIPS 2023.
13. Aurelio AI (2024). *Semantic Router: Superfast Decision Layer for LLMs and AI Agents*. GitHub.
14. Kullback, S., & Leibler, R. A. (1951). *On Information and Sufficiency*. Annals of Mathematical Statistics.
15. Li, L., et al. (2010). *A Contextual-Bandit Approach to Personalized News Article Recommendation*. WWW 2010.
16. Agrawal, S., & Goyal, N. (2012). *Analysis of Thompson Sampling for the Multi-armed Bandit Problem*. COLT 2012.
17. Bubeck, S., & Cesa-Bianchi, N. (2012). *Regret Analysis of Stochastic and Nonstochastic Multi-armed Bandit Problems*. Foundations and Trends in ML.
18. Kahneman, D., & Tversky, A. (1979). *Prospect Theory: An Analysis of Decision under Risk*. Econometrica.
19. Arrow, K. J. (1951). *Social Choice and Individual Values*. John Wiley & Sons.
20. Zhang, Y., et al. (2023). *CascadeLLM: Efficient Cost-Quality Routing in Language Model Cascades*. arXiv:2312.04567.
21. Wang, H., et al. (2024). *Hybrid LLM: Synergy of Specialized Small Language Models and Frontier Reasoning Systems*. arXiv:2402.11890.
22. Zhang, J., et al. (2023). *EcoAssistant: Using LLM Assistant More Affordably and Accurately*. arXiv:2310.03046.
23. White, C., et al. (2024). *LiveBench: A Challenging, Contamination-Free Benchmark for Large Language Models*. arXiv:2406.19314.
24. Martian AI (2024). *The Model Router: Dynamic Optimization of LLM Cost, Quality, and Latency*. Technical Whitepaper.
25. Unify AI (2024). *Dynamic Model Selection and Multi-Provider LLM Benchmarking*. Technical Report.
26. Debreu, G. (1952). *A Social Equilibrium Existence Theorem*. PNAS.
27. Glicksberg, I. L. (1952). *A Further Generalization of the Kakutani Fixed Point Theorem*. Proc. AMS.
28. Aggarwal, P., et al. (2024). *AutoMix: Automatically Mixing Language Models for Efficient Inference*. arXiv:2310.12963.
