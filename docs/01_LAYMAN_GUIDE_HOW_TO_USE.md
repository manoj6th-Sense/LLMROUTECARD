# The Plain English Guide: How to Use Scorecard Router

> **Welcome!** If you've ever felt that routing LLMs is either too complicated, too expensive, or full of unpredictable AI surprises, this guide is for you. No PhD required.

---

## 💡 1. The Core Problem: Why Your AI Bill is Skyrocketing

When building AI applications or multi-agent workflows (e.g., automated coding, document analysis, customer support), people usually make one of two mistakes:

```
Mistake A: "Always Use the Best Model"
─────────────────────────────────────────────
• Using GPT-5 / Claude 3.5 Sonnet for EVERYTHING (even simple 2-word classifications).
• Result: Your API bill explodes to $10,000/month for tasks that could have cost $200.

Mistake B: "Always Use the Cheapest Model"
─────────────────────────────────────────────
• Using mini/flash models for everything to save money.
• Result: The cheap model fails, gets stuck in loops, and retries 6 times.
• Surprise: You end up paying MORE money in retry tokens than if you used the smart model once!
```

This phenomenon is called **Cost Inversion**.

---

## 🛠️ 2. The Solution: The "Three Workers" Analogy

Think of your LLM pool as three employees on your project team:

| Worker Archetype | Real-World Example | Cost per 1M Tokens | Best Used For |
| :--- | :--- | :---: | :--- |
| 🧠 **Albert the Genius** (Frontier Reasoner) | DeepSeek-R1, Claude 3.5 Sonnet | $\$15.00 - \$50.00$ | Final verification, critical code generation, complex risk analysis. |
| 💼 **Sam the Workhorse** (General 32B/70B) | Qwen-2.5-32B, Llama-3.3-70B | $\$1.00 - $\$3.00$ | Standard coding, summaries, drafting, routine tasks. |
| ⚡ **Billy the Speed-Runner** (Lightweight SLM) | Llama-3.2-3B, Nova-Micro | $\$0.05 - $\$0.30$ | Metadata extraction, keyword tagging, simple filtering. |

**Scorecard Router** is the smart project manager that looks at every incoming task and dynamically picks the right worker.

---

## 🎛️ 3. How the Scorecard Works (The Sound Equalizer)

Just like a music equalizer adjusts Bass, Mid, and Treble for jazz vs. rock, the Scorecard automatically adjusts **Quality**, **Cost**, and **Speed** sliders:

```
Task Type: "Verify High-Stakes Financial Audit"
[Quality]  ████████████████████ 75%  ──► Dispatches: Albert (Genius)
[Speed]    ████ 15%
[Cost]     ██ 10%

Task Type: "Draft Python Function"
[Cost]     ████████████ 45%          ──► Dispatches: Sam (Workhorse)
[Quality]  ████████ 30%
[Speed]    ██████ 25%

Task Type: "Out of Budget Alert / Emergency"
[Cost]     ████████████████ 60%      ──► Dispatches: Billy (Speed-Runner)
[Speed]    ████████ 25%
[Quality]  ████ 15%
```

---

## 🚀 4. Three-Minute Quickstart

### Step 1: Install
```bash
git clone https://github.com/manojnayak/scorecard-router.git
cd scorecard-router
pip install -e .
```

### Step 2: Run Your First Routing Decision
Create a file called `my_router.py`:

```python
from scorecard import (
    Model, TaskContext, TaskPhase, AgentRole, OperationalDomain,
    create_productivity_scorecard
)

# 1. Define your available models
models = [
    Model(name="Frontier-Reasoner", input_price_per_1m=15.0, output_price_per_1m=30.0, avg_ttft_ms=800, avg_tbt_ms=15),
    Model(name="Workhorse-32B",     input_price_per_1m=2.0,  output_price_per_1m=4.0,  avg_ttft_ms=300, avg_tbt_ms=8),
    Model(name="Lightweight-8B",    input_price_per_1m=0.2,  output_price_per_1m=0.4,  avg_ttft_ms=120, avg_tbt_ms=3),
]

# 2. Pick a pre-built scorecard template
scorecard = create_productivity_scorecard(models)

# 3. Create a task description
task = TaskContext(
    task_id="TASK-001",
    prompt="Refactor database connection pool with async context manager.",
    agent_role=AgentRole.EXECUTOR,
    phase=TaskPhase.REFINEMENT,
    vertical=OperationalDomain.PRODUCTIVITY,
    predicted_input_tokens=1500,
    predicted_output_tokens=400
)

# 4. Route!
chosen_model, snapshot = scorecard.route(task)
print(f"🎉 Best Model for this task: {chosen_model}")
```

Run it:
```bash
python my_router.py
```

---

## 🔌 5. Connecting Real API Providers (OpenRouter, AWS Bedrock, OpenAI)

Connecting to live providers takes less than 10 lines of code:

```python
import os
from scorecard import Scorecard, Model, TaskContext, create_agentic_scorecard

# Define real provider model IDs
MODELS = [
    Model(name="openrouter/deepseek/deepseek-r1", input_price_per_1m=0.55, output_price_per_1m=2.19, avg_ttft_ms=1200, avg_tbt_ms=25),
    Model(name="bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0", input_price_per_1m=3.00, output_price_per_1m=15.00, avg_ttft_ms=650, avg_tbt_ms=15),
    Model(name="openrouter/qwen/qwen-2.5-coder-32b-instruct", input_price_per_1m=0.18, output_price_per_1m=0.18, avg_ttft_ms=250, avg_tbt_ms=8),
]

scorecard = create_agentic_scorecard(MODELS)
chosen_model, snapshot = scorecard.route(task)

# Dispatch to OpenRouter or Bedrock
if "openrouter" in chosen_model:
    from openai import OpenAI
    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.getenv("OPENROUTER_API_KEY"))
    response = client.chat.completions.create(
        model=chosen_model.replace("openrouter/", ""),
        messages=[{"role": "user", "content": task.prompt}]
    )
    print(response.choices[0].message.content)
```

---

## 📈 6. How Do I Know It's Saving Money?

Every time Scorecard Router runs, it outputs an **Immutable Audit Snapshot**:
1. **Model Rankings**: Exact scores for all evaluated models.
2. **CPSR (Cost Per Successful Run)**: Estimates the real dollar cost including retry risks.
3. **Override Log**: Tells you if a model was disqualified because its prompt was too big or it violated your maximum latency SLA.

Check [`examples/01_quickstart_routing.py`](../examples/01_quickstart_routing.py) to see it in action!
