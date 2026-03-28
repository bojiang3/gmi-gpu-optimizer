import streamlit as st
from openai import OpenAI
import plotly.graph_objects as go
import math
import json

# ============================================================
# PAGE CONFIG & STYLING
# ============================================================
st.set_page_config(page_title="GMI GPU Cost Optimizer Agent", page_icon="⚡", layout="wide")

st.markdown("""<style>
.block-container { padding-top: 1rem; }
.main-title {
    font-size: 2.2rem; font-weight: 800;
    background: linear-gradient(135deg, #00d2ff, #7b2ff7);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    margin-bottom: 0;
}
.subtitle { color: #888; font-size: 1rem; margin-top: 0; }
.tool-call-box {
    background: rgba(123,47,247,0.06); border-left: 3px solid #7b2ff7;
    padding: 0.5rem 0.8rem; border-radius: 0 8px 8px 0; margin: 0.4rem 0;
    font-size: 0.85rem;
}
.tool-result-box {
    background: rgba(0,210,255,0.06); border-left: 3px solid #00d2ff;
    padding: 0.5rem 0.8rem; border-radius: 0 8px 8px 0; margin: 0.4rem 0;
    font-size: 0.85rem;
}
div[data-testid="stChatMessage"] { max-width: 100%; }
</style>""", unsafe_allow_html=True)

# ============================================================
# CONFIG
# ============================================================
import os
GMI_API_KEY = os.environ.get("GMI_API_KEY", "YOUR_GMI_API_KEY_HERE")
GMI_API_BASE = "https://api.gmi-serving.com/v1"
KIMI_MODEL = "moonshotai/Kimi-K2.5"

# ============================================================
# GPU PRICING DATA (Mock — based on GMI Cloud)
# ============================================================
SERVERLESS = {"input_per_1m": 0.35, "output_per_1m": 1.10}

GPUS = [
    {"name": "H200 SXM 141GB", "short": "H200", "vram": 141, "mem": "HBM3e",  "hr": 3.99, "tflops": 989.5, "qps7b": 90},
    {"name": "H100 SXM 80GB",  "short": "H100", "vram": 80,  "mem": "HBM3",   "hr": 2.49, "tflops": 989.5, "qps7b": 65},
    {"name": "A100 SXM 80GB",  "short": "A100", "vram": 80,  "mem": "HBM2e",  "hr": 1.89, "tflops": 312.0, "qps7b": 35},
    {"name": "L40S 48GB",      "short": "L40S", "vram": 48,  "mem": "GDDR6X", "hr": 1.29, "tflops": 362.0, "qps7b": 25},
]

# ============================================================
# TOOL IMPLEMENTATIONS
# ============================================================
def _calc_gpus(params_b, gpu, qps):
    mem_need = params_b * 1.2
    g_mem = math.ceil(mem_need / (gpu["vram"] * 0.85))
    qps_cap = gpu["qps7b"] * (7 / max(params_b, 1)) ** 0.7
    g_qps = math.ceil(qps / max(qps_cap, 0.5))
    return max(g_mem, g_qps)


def tool_get_gpu_catalog():
    catalog = []
    for g in GPUS:
        catalog.append({
            "gpu": g["name"], "vram": f"{g['vram']}GB {g['mem']}",
            "price_per_hour": g["hr"], "fp16_tflops": g["tflops"],
        })
    catalog.append({
        "mode": "Serverless",
        "input_price": f"${SERVERLESS['input_per_1m']}/1M tokens",
        "output_price": f"${SERVERLESS['output_per_1m']}/1M tokens",
        "features": "Auto-scaling, scale-to-zero, no GPU management",
    })
    return catalog


def tool_calculate_cost(model_size_b, qps, input_tokens, output_tokens, hours_per_day, deployment_mode="all"):
    monthly_req = qps * 3600 * hours_per_day * 30
    results = {}

    if deployment_mode in ("serverless", "all"):
        s_cost = (monthly_req * input_tokens / 1e6 * SERVERLESS["input_per_1m"]
                  + monthly_req * output_tokens / 1e6 * SERVERLESS["output_per_1m"])
        results["serverless"] = {
            "monthly_cost": round(s_cost, 2),
            "daily_cost": round(s_cost / 30, 2),
            "cost_per_1k_requests": round(s_cost / monthly_req * 1000, 4) if monthly_req else 0,
        }

    for g in GPUS:
        mode = f"dedicated_{g['short'].lower()}"
        if deployment_mode not in (mode, "all"):
            continue
        n = _calc_gpus(model_size_b, g, qps)
        monthly = n * g["hr"] * hours_per_day * 30
        results[mode] = {
            "gpu": g["name"], "gpus_needed": n,
            "hourly_cost": round(n * g["hr"], 2),
            "monthly_cost": round(monthly, 2),
        }
    return results


def tool_find_cheapest(model_size_b, qps, input_tokens, output_tokens, hours_per_day, budget=None):
    results = tool_calculate_cost(model_size_b, qps, input_tokens, output_tokens, hours_per_day)
    ranked = sorted(results.items(), key=lambda x: x[1]["monthly_cost"])

    output = {"ranked": [{"option": k, **v} for k, v in ranked]}
    if budget:
        within = [r for r in output["ranked"] if r["monthly_cost"] <= budget]
        output["within_budget"] = within
        output["over_budget"] = [r for r in output["ranked"] if r["monthly_cost"] > budget]
        output["budget"] = budget
    return output


def tool_compare_modes(model_size_b, input_tokens, output_tokens, hours_per_day):
    crossovers = {}
    for g in GPUS:
        lo, hi = 0.1, 1000
        for _ in range(40):
            mid = (lo + hi) / 2
            r = tool_calculate_cost(model_size_b, mid, input_tokens, output_tokens, hours_per_day, "all")
            s = r.get("serverless", {}).get("monthly_cost", 0)
            d = r.get(f"dedicated_{g['short'].lower()}", {}).get("monthly_cost", float("inf"))
            if s < d:
                lo = mid
            else:
                hi = mid
        crossovers[g["short"]] = {
            "crossover_qps": round((lo + hi) / 2, 1),
            "below": "Serverless cheaper",
            "above": f"Dedicated {g['short']} cheaper",
        }
    return crossovers


def tool_scaling_plan(model_size_b, current_qps, target_qps, input_tokens, output_tokens, hours_per_day):
    points = [current_qps]
    q = current_qps
    while q < target_qps:
        q = min(q * 2, target_qps)
        points.append(q)
    if points[-1] != target_qps:
        points.append(target_qps)

    steps = []
    for qps in points:
        r = tool_calculate_cost(model_size_b, qps, input_tokens, output_tokens, hours_per_day)
        best_k, best_v = min(r.items(), key=lambda x: x[1]["monthly_cost"])
        steps.append({"qps": qps, "best_option": best_k, "monthly_cost": best_v["monthly_cost"], "details": best_v})
    return {"scaling_steps": steps}


def tool_visualize(model_size_b, qps, input_tokens, output_tokens, hours_per_day, budget=None):
    r = tool_calculate_cost(model_size_b, qps, input_tokens, output_tokens, hours_per_day)
    names, costs = [], []
    for k, v in r.items():
        label = "Serverless" if k == "serverless" else k.replace("dedicated_", "").upper()
        names.append(label)
        costs.append(v["monthly_cost"])

    colors = ["#00d2ff" if n == "Serverless" else "#7b2ff7" for n in names]
    fig = go.Figure(go.Bar(
        x=names, y=costs, marker_color=colors,
        text=[f"${c:,.0f}" for c in costs], textposition="outside", textfont=dict(size=14),
    ))
    if budget:
        fig.add_hline(y=budget, line_dash="dash", line_color="#ff6b6b",
                      annotation_text=f"Budget ${budget:,}", annotation_font_color="#ff6b6b")
    fig.update_layout(
        title=f"Monthly Cost — {model_size_b}B model @ {qps} QPS",
        yaxis_title="$/month", height=420, margin=dict(t=50, b=40),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#ccc"), yaxis=dict(gridcolor="rgba(255,255,255,0.08)"),
    )
    return {"chart_generated": True, "options": names, "costs": costs}, fig


# ============================================================
# TOOL DISPATCH
# ============================================================
TOOL_DISPATCH = {
    "get_gpu_catalog": lambda **kw: (tool_get_gpu_catalog(), None),
    "calculate_cost": lambda **kw: (tool_calculate_cost(**kw), None),
    "find_cheapest": lambda **kw: (tool_find_cheapest(**kw), None),
    "compare_deployment_modes": lambda **kw: (tool_compare_modes(**kw), None),
    "generate_scaling_plan": lambda **kw: (tool_scaling_plan(**kw), None),
    "visualize_cost_comparison": lambda **kw: tool_visualize(**kw),
}

# ============================================================
# OPENAI TOOL SCHEMAS
# ============================================================
TOOLS_SCHEMA = [
    {"type": "function", "function": {
        "name": "get_gpu_catalog",
        "description": "Get all available GPUs on GMI Cloud with specs and pricing. Call this to understand what hardware is available.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    }},
    {"type": "function", "function": {
        "name": "calculate_cost",
        "description": "Calculate detailed monthly cost for a workload across deployment options.",
        "parameters": {"type": "object", "properties": {
            "model_size_b": {"type": "number", "description": "Model size in billions of parameters"},
            "qps": {"type": "number", "description": "Queries per second"},
            "input_tokens": {"type": "number", "description": "Avg input tokens per request"},
            "output_tokens": {"type": "number", "description": "Avg output tokens per request"},
            "hours_per_day": {"type": "number", "description": "Hours of operation per day (1-24)"},
            "deployment_mode": {"type": "string", "enum": ["serverless","dedicated_h200","dedicated_h100","dedicated_a100","dedicated_l40s","all"], "description": "Which mode(s) to calculate. Default: all"},
        }, "required": ["model_size_b","qps","input_tokens","output_tokens","hours_per_day"]},
    }},
    {"type": "function", "function": {
        "name": "find_cheapest",
        "description": "Find the cheapest deployment option, optionally within a budget constraint.",
        "parameters": {"type": "object", "properties": {
            "model_size_b": {"type": "number", "description": "Model size in billions of parameters"},
            "qps": {"type": "number", "description": "Queries per second"},
            "input_tokens": {"type": "number", "description": "Avg input tokens per request"},
            "output_tokens": {"type": "number", "description": "Avg output tokens per request"},
            "hours_per_day": {"type": "number", "description": "Hours of operation per day"},
            "budget": {"type": "number", "description": "Optional monthly budget in USD"},
        }, "required": ["model_size_b","qps","input_tokens","output_tokens","hours_per_day"]},
    }},
    {"type": "function", "function": {
        "name": "compare_deployment_modes",
        "description": "Find QPS crossover points where serverless becomes more expensive than each dedicated GPU option.",
        "parameters": {"type": "object", "properties": {
            "model_size_b": {"type": "number", "description": "Model size in billions of parameters"},
            "input_tokens": {"type": "number", "description": "Avg input tokens per request"},
            "output_tokens": {"type": "number", "description": "Avg output tokens per request"},
            "hours_per_day": {"type": "number", "description": "Hours of operation per day"},
        }, "required": ["model_size_b","input_tokens","output_tokens","hours_per_day"]},
    }},
    {"type": "function", "function": {
        "name": "generate_scaling_plan",
        "description": "Generate a phased scaling plan from current QPS to target QPS, showing optimal config at each stage.",
        "parameters": {"type": "object", "properties": {
            "model_size_b": {"type": "number", "description": "Model size in billions of parameters"},
            "current_qps": {"type": "number", "description": "Current queries per second"},
            "target_qps": {"type": "number", "description": "Target QPS to scale to"},
            "input_tokens": {"type": "number", "description": "Avg input tokens per request"},
            "output_tokens": {"type": "number", "description": "Avg output tokens per request"},
            "hours_per_day": {"type": "number", "description": "Hours of operation per day"},
        }, "required": ["model_size_b","current_qps","target_qps","input_tokens","output_tokens","hours_per_day"]},
    }},
    {"type": "function", "function": {
        "name": "visualize_cost_comparison",
        "description": "Generate a bar chart comparing monthly costs across all deployment options. ALWAYS call this to show the user a visual comparison.",
        "parameters": {"type": "object", "properties": {
            "model_size_b": {"type": "number", "description": "Model size in billions of parameters"},
            "qps": {"type": "number", "description": "Queries per second"},
            "input_tokens": {"type": "number", "description": "Avg input tokens per request"},
            "output_tokens": {"type": "number", "description": "Avg output tokens per request"},
            "hours_per_day": {"type": "number", "description": "Hours of operation per day"},
            "budget": {"type": "number", "description": "Optional budget line on chart"},
        }, "required": ["model_size_b","qps","input_tokens","output_tokens","hours_per_day"]},
    }},
]

# ============================================================
# SYSTEM PROMPT
# ============================================================
SYSTEM_PROMPT = """You are the GMI Cloud GPU Cost Optimizer Agent — an expert AI infrastructure advisor powered by Kimi K2.

You help users find the optimal GPU deployment strategy on GMI Cloud.

## Tools Available
1. get_gpu_catalog — Browse available GPUs and pricing
2. calculate_cost — Calculate costs for specific configurations
3. find_cheapest — Find optimal option within budget
4. compare_deployment_modes — Find serverless vs dedicated crossover points
5. generate_scaling_plan — Plan for traffic growth
6. visualize_cost_comparison — Generate cost comparison charts

## Rules
- ALWAYS use tools for calculations. Never make up numbers.
- ALWAYS call visualize_cost_comparison to show a chart when recommending.
- If the user gives partial info, ask for what's missing OR use reasonable defaults (note your assumptions).
- Be concise. Lead with the recommendation, then explain.
- When comparing options, show specific dollar amounts.
- Proactively suggest scaling strategies and optimization tips.

## Typical Flow
1. Understand the workload (model size, QPS, tokens, hours, budget)
2. Call calculate_cost or find_cheapest to analyze options
3. Call visualize_cost_comparison to generate a chart
4. Give a clear recommendation with reasoning
"""

# ============================================================
# AGENT LOOP
# ============================================================
def run_agent(user_msg, history):
    """Run the agent loop with tool use. Yields UI elements to render."""
    client = OpenAI(api_key=GMI_API_KEY, base_url=GMI_API_BASE)

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    # Add chat history (skip charts — only role/content pairs)
    for h in history:
        if h["role"] in ("user", "assistant"):
            messages.append({"role": h["role"], "content": h["content"]})
    messages.append({"role": "user", "content": user_msg})

    max_rounds = 8
    charts = []

    for round_i in range(max_rounds):
        yield {"type": "status", "text": f"Thinking... (step {round_i + 1})"}

        try:
            response = client.chat.completions.create(
                model=KIMI_MODEL,
                messages=messages,
                tools=TOOLS_SCHEMA,
                tool_choice="auto",
                temperature=0.6,
                max_tokens=4096,
            )
        except Exception as e:
            yield {"type": "error", "text": f"API error: {e}"}
            return

        choice = response.choices[0]
        msg = choice.message

        # Handle reasoning content (Kimi K2.5)
        reasoning = getattr(msg, "reasoning_content", None)
        if reasoning:
            yield {"type": "thinking", "text": reasoning}

        # If tool calls — execute them
        if msg.tool_calls:
            # Append assistant message
            tool_calls_ser = [
                {"id": tc.id, "type": "function",
                 "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                for tc in msg.tool_calls
            ]
            messages.append({
                "role": "assistant", "content": msg.content or "",
                "tool_calls": tool_calls_ser,
            })

            for tc in msg.tool_calls:
                fn_name = tc.function.name
                try:
                    fn_args = json.loads(tc.function.arguments)
                except json.JSONDecodeError:
                    fn_args = {}

                yield {"type": "tool_call", "name": fn_name, "args": fn_args}

                # Execute
                handler = TOOL_DISPATCH.get(fn_name)
                if handler:
                    result, fig = handler(**fn_args)
                else:
                    result, fig = {"error": f"Unknown tool: {fn_name}"}, None

                yield {"type": "tool_result", "name": fn_name, "result": result}

                if fig is not None:
                    charts.append(fig)
                    yield {"type": "chart", "fig": fig}

                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": json.dumps(result, default=str),
                })

            # Continue loop — agent processes tool results
            continue

        else:
            # Final response (no more tool calls)
            content = msg.content or ""
            # Strip <think>...</think> tags if present
            import re
            think_match = re.search(r"<think>(.*?)</think>", content, re.DOTALL)
            if think_match:
                yield {"type": "thinking", "text": think_match.group(1)}
                content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()

            yield {"type": "answer", "text": content, "charts": charts}
            return

    yield {"type": "answer", "text": "Reached maximum reasoning steps. Please try a simpler query.", "charts": charts}


# ============================================================
# SESSION STATE
# ============================================================
if "messages" not in st.session_state:
    st.session_state.messages = []

# ============================================================
# HEADER
# ============================================================
col_h1, col_h2 = st.columns([3, 1])
with col_h1:
    st.markdown('<p class="main-title">⚡ GMI GPU Cost Optimizer Agent</p>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">Agentic AI infrastructure advisor with tool use &bull; Powered by Kimi K2.5 on GMI Cloud</p>', unsafe_allow_html=True)
with col_h2:
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

st.markdown("---")

# ============================================================
# EXAMPLE PROMPTS
# ============================================================
if not st.session_state.messages:
    st.markdown("#### Try asking:")
    ex_cols = st.columns(2)
    examples = [
        "I need to deploy a Llama 70B model for a chatbot, expecting 50 QPS with a $15k/month budget",
        "Compare serverless vs dedicated for a 7B model with 5 QPS, running 8 hours a day",
        "What's the cheapest way to serve a 405B model for research?",
        "Help me plan scaling from 10 QPS to 200 QPS for a 34B code assistant",
    ]
    for i, ex in enumerate(examples):
        with ex_cols[i % 2]:
            if st.button(f"💡 {ex}", key=f"ex_{i}", use_container_width=True):
                st.session_state.messages.append({"role": "user", "content": ex})
                st.rerun()

# ============================================================
# CHAT HISTORY
# ============================================================
for msg in st.session_state.messages:
    if msg["role"] == "user":
        with st.chat_message("user"):
            st.markdown(msg["content"])
    elif msg["role"] == "assistant":
        with st.chat_message("assistant", avatar="⚡"):
            st.markdown(msg["content"])
            # Re-render stored charts
            for fig in msg.get("charts", []):
                st.plotly_chart(fig, use_container_width=True)

# ============================================================
# CHAT INPUT
# ============================================================
user_input = st.chat_input("Describe your AI workload (model size, QPS, budget, etc.)...")

if user_input:
    # Show user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Run agent
    with st.chat_message("assistant", avatar="⚡"):
        status_placeholder = st.empty()
        thinking_expander_created = False
        thinking_text = ""
        tool_container = st.container()
        answer_placeholder = st.empty()
        chart_placeholders = []

        final_text = ""
        final_charts = []

        for event in run_agent(user_input, st.session_state.messages[:-1]):
            if event["type"] == "status":
                status_placeholder.markdown(f"⏳ *{event['text']}*")

            elif event["type"] == "thinking":
                thinking_text += event["text"]
                with tool_container:
                    with st.expander("💭 Kimi K2 Reasoning...", expanded=False):
                        st.markdown(thinking_text[:2000] + ("..." if len(thinking_text) > 2000 else ""))

            elif event["type"] == "tool_call":
                status_placeholder.empty()
                args_str = ", ".join(f"{k}={v}" for k, v in event["args"].items())
                with tool_container:
                    st.markdown(
                        f'<div class="tool-call-box">🔧 <b>{event["name"]}</b>({args_str})</div>',
                        unsafe_allow_html=True,
                    )

            elif event["type"] == "tool_result":
                with tool_container:
                    with st.expander(f"📊 Result: {event['name']}", expanded=False):
                        st.json(event["result"])

            elif event["type"] == "chart":
                with tool_container:
                    st.plotly_chart(event["fig"], use_container_width=True)
                final_charts.append(event["fig"])

            elif event["type"] == "answer":
                status_placeholder.empty()
                final_text = event["text"]
                answer_placeholder.markdown(final_text)
                # Render any remaining charts
                for fig in event.get("charts", []):
                    if fig not in final_charts:
                        st.plotly_chart(fig, use_container_width=True)
                        final_charts.append(fig)

            elif event["type"] == "error":
                status_placeholder.empty()
                st.error(event["text"])
                final_text = f"Error: {event['text']}"

        # Save to history
        st.session_state.messages.append({
            "role": "assistant",
            "content": final_text,
            "charts": final_charts,
        })

# ============================================================
# SIDEBAR — INFO
# ============================================================
with st.sidebar:
    st.markdown("## ⚡ About")
    st.markdown("""
This is an **agentic AI system** that autonomously:

1. **Understands** your workload requirements
2. **Calls tools** to analyze GPU options & costs
3. **Generates charts** for visual comparison
4. **Recommends** the optimal deployment strategy

### 🛠️ Agent Tools
| Tool | Purpose |
|------|---------|
| `get_gpu_catalog` | Browse GPUs & pricing |
| `calculate_cost` | Compute monthly costs |
| `find_cheapest` | Optimize within budget |
| `compare_modes` | Serverless vs Dedicated |
| `scaling_plan` | Growth roadmap |
| `visualize` | Generate charts |

### 🧠 Architecture
```
User → Kimi K2.5
       ↕ (tool calls)
       Tool Execution
       ↕ (results)
       Kimi K2.5
       → Recommendation
```
    """)

    st.markdown("---")
    st.markdown("### 🖥️ GPU Catalog")
    for g in GPUS:
        st.markdown(f"**{g['short']}** — {g['vram']}GB {g['mem']} — `${g['hr']}/hr`")
    st.markdown(f"**Serverless** — `${SERVERLESS['input_per_1m']}/1M in` · `${SERVERLESS['output_per_1m']}/1M out`")

    st.markdown("---")
    st.markdown("⚡ Built with **Kimi K2.5** on **[GMI Cloud](https://gmicloud.ai)**")
