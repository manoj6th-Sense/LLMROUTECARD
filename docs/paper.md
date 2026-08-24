# Scorecard-Driven Dynamic Model Routing in Multi-Agent Pipelines

## An Interpretable Multi-Criteria Framework for Cost-Aware Orchestration

**Manoj Nayak**  
6th Sense, Dubai  
manoj@6thsense.ai

---

## Abstract

Recent empirical work has shown that LLM list price and real-world task cost can diverge by an order of magnitude -- a $10-per-million-token model can cost $26.40 per completed task while a $30 model costs $8.39. Yet the multi-agent orchestration literature continues to treat routing as a binary classification problem: cheap or strong, with no transparent, auditable decision surface.

We propose the **scorecard** as an orchestration primitive: a multi-criteria, per-task, human-interpretable ranking framework that makes model selection a governed process, not a hidden optimization. Our framework introduces three novel criteria -- **task entropy**, **agent agreement**, and **regret margin** -- alongside dynamic weight assignment conditioned on agent role, task phase, and business vertical. We evaluate across three production verticals (BFSI risk analysis, AI/data science, wellness content generation) and demonstrate that scorecard-driven routing achieves superior cost-efficiency while maintaining interpretability and human oversight.

---

## 1. Introduction

[To be completed: Elliott Short empirical finding, multi-agent orchestration gap, contribution summary]

## 2. Related Work

### 2.1 Learned Routers
[RouteLLM, IRT Routing, AMRO-S]

### 2.2 Multi-Criteria Decision Making for LLM Routing
[AHP-SAW frameworks]

### 2.3 Multi-Agent Orchestration
[GraphPlanner, Iterative Critique-and-Routing]

## 3. The Scorecard Framework

### 3.1 Formal Definition

A scorecard S for a given task tau is defined as:

```
S(tau) = <M, C, W, Phi, Theta, Omega, Delta>
```

Where:
- M = {m_1, m_2, ..., m_n}: Set of candidate models
- C = {c_1, c_2, ..., c_k}: Set of evaluation criteria
- W(tau) in R^k: Dynamic weight vector
- Phi: M x C -> R: Scoring function
- Theta: R -> [0,1]: Normalization function
- Omega: R^n -> R^n: Ranking function
- Delta: S -> {0,1}: Override policy

### 3.2 Criteria

#### 3.2.1 Cost (Empirical)
```
actual_cost = (input_tokens * rate + output_tokens * rate) / success_rate
```

#### 3.2.2 Quality
```
quality = 0.7 * Pass@1 + 0.3 * confidence_score
```

#### 3.2.3 Latency
```
latency = TTFT + TBT * predicted_output_tokens
```

#### 3.2.4 Task Entropy (Novel)
```
entropy = f(prompt_length, complexity_markers)
```

#### 3.2.5 Agent Agreement (Novel)
```
agreement = mean(similarity(model_i_output, model_j_output))
```

#### 3.2.6 Regret Margin (Novel)
```
regret = score(m_1) - score(m_2*)
```

### 3.3 Dynamic Weight Assignment

```
W(tau) = f(agent_role, task_phase, vertical, urgency, budget_status)
```

## 4. Multi-Agent Pipeline Integration

[Architecture diagram and state passing]

## 5. Empirical Evaluation

### 5.1 Baselines
- Always-strong
- Always-cheap
- AHP-SAW binary router
- AMRO-S

### 5.2 Metrics
- Sufficiency Rate (SR)
- Cost Per Sufficient Response (CPSR)
- Routing Stability
- Human Override Rate

### 5.3 Results

[To be completed with actual data]

## 6. Case Study: Production Deployment

### 6.1 BFSI Risk (Optqo)
### 6.2 AI/Data Science (ModelForge)
### 6.3 Wellness Content (Rivaa)

## 7. Conclusion

## References

1. Short, E. et al. (2026). "The Real Cost of LLM Inference." LinkedIn Engineering.
2. [AMRO-S paper]
3. [RouteLLM paper]
4. [AHP-SAW routing paper]
5. [GraphPlanner paper]

## Appendix A: Implementation Details

## Appendix B: Hyperparameter Settings
