from http.server import BaseHTTPRequestHandler
import json
import os
import math

from openai import OpenAI

# ============================================================
# CONFIG
# ============================================================
GMI_API_KEY = os.environ.get("GMI_API_KEY", "")
GMI_API_BASE = "https://api.gmi-serving.com/v1"
KIMI_MODEL = "moonshotai/Kimi-K2.5"

# ============================================================
# GPU DATA (Mock)
# ============================================================
SERVERLESS = {"input_per_1m": 0.35, "output_per_1m": 1.10}
GPUS = [
    {"name": "H200 SXM 141GB", "short": "H200", "vram": 141, "mem": "HBM3e",  "hr": 3.99, "tflops": 989.5, "qps7b": 90},
    {"name": "H100 SXM 80GB",  "short": "H100", "vram": 80,  "mem": "HBM3",   "hr": 2.49, "tflops": 989.5, "qps7b": 65},
    {"name": "A100 SXM 80GB",  "short": "A100", "vram": 80,  "mem": "HBM2e",  "hr": 1.89, "tflops": 312.0, "qps7b": 35},
    {"name": "L40S 48GB",      "short": "L40S", "vram": 48,  "mem": "GDDR6X", "hr": 1.29, "tflops": 362.0, "qps7b": 25},
]

# ============================================================
# TOOLS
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
        catalog.append({"gpu": g["name"], "vram": f"{g['vram']}GB {g['mem']}", "price_per_hour": g["hr"], "fp16_tflops": g["tflops"]})
    catalog.append({"mode": "Serverless", "input_price": f"${SERVERLESS['input_per_1m']}/1M tokens", "output_price": f"${SERVERLESS['output_per_1m']}/1M tokens", "features": "Auto-scaling, scale-to-zero"})
    return catalog

def tool_calculate_cost(model_size_b, qps, input_tokens, output_tokens, hours_per_day, deployment_mode="all"):
    monthly_req = qps * 3600 * hours_per_day * 30
    results = {}
    if deployment_mode in ("serverless", "all"):
        s = monthly_req * input_tokens / 1e6 * SERVERLESS["input_per_1m"] + monthly_req * output_tokens / 1e6 * SERVERLESS["output_per_1m"]
        results["serverless"] = {"monthly_cost": round(s, 2), "daily_cost": round(s / 30, 2)}
    for g in GPUS:
        mode = f"dedicated_{g['short'].lower()}"
        if deployment_mode not in (mode, "all"):
            continue
        n = _calc_gpus(model_size_b, g, qps)
        m = n * g["hr"] * hours_per_day * 30
        results[mode] = {"gpu": g["name"], "gpus_needed": n, "hourly_cost": round(n * g["hr"], 2), "monthly_cost": round(m, 2)}
    return results

def tool_find_cheapest(model_size_b, qps, input_tokens, output_tokens, hours_per_day, budget=None):
    results = tool_calculate_cost(model_size_b, qps, input_tokens, output_tokens, hours_per_day)
    ranked = sorted(results.items(), key=lambda x: x[1]["monthly_cost"])
    out = {"ranked": [{"option": k, **v} for k, v in ranked]}
    if budget:
        out["within_budget"] = [r for r in out["ranked"] if r["monthly_cost"] <= budget]
        out["over_budget"] = [r for r in out["ranked"] if r["monthly_cost"] > budget]
    return out

def tool_compare_modes(model_size_b, input_tokens, output_tokens, hours_per_day):
    crossovers = {}
    for g in GPUS:
        lo, hi = 0.1, 1000
        for _ in range(30):
            mid = (lo + hi) / 2
            r = tool_calculate_cost(model_size_b, mid, input_tokens, output_tokens, hours_per_day)
            s = r.get("serverless", {}).get("monthly_cost", 0)
            d = r.get(f"dedicated_{g['short'].lower()}", {}).get("monthly_cost", float("inf"))
            if s < d: lo = mid
            else: hi = mid
        crossovers[g["short"]] = {"crossover_qps": round((lo + hi) / 2, 1), "below": "Serverless cheaper", "above": f"Dedicated {g['short']} cheaper"}
    return crossovers

def tool_scaling_plan(model_size_b, current_qps, target_qps, input_tokens, output_tokens, hours_per_day):
    points = [current_qps]
    q = current_qps
    while q < target_qps:
        q = min(q * 2, target_qps)
        points.append(q)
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
    return {"chart": True, "names": names, "costs": costs, "budget": budget, "title": f"Monthly Cost — {model_size_b}B model @ {qps} QPS"}

TOOL_DISPATCH = {
    "get_gpu_catalog": lambda **kw: tool_get_gpu_catalog(),
    "calculate_cost": lambda **kw: tool_calculate_cost(**kw),
    "find_cheapest": lambda **kw: tool_find_cheapest(**kw),
    "compare_deployment_modes": lambda **kw: tool_compare_modes(**kw),
    "generate_scaling_plan": lambda **kw: tool_scaling_plan(**kw),
    "visualize_cost_comparison": lambda **kw: tool_visualize(**kw),
}

TOOLS_SCHEMA = [
    {"type": "function", "function": {"name": "get_gpu_catalog", "description": "Get available GPUs on GMI Cloud with specs and pricing.", "parameters": {"type": "object", "properties": {}, "required": []}}},
    {"type": "function", "function": {"name": "calculate_cost", "description": "Calculate monthly cost for a workload.", "parameters": {"type": "object", "properties": {"model_size_b": {"type": "number"}, "qps": {"type": "number"}, "input_tokens": {"type": "number"}, "output_tokens": {"type": "number"}, "hours_per_day": {"type": "number"}, "deployment_mode": {"type": "string", "enum": ["serverless","dedicated_h200","dedicated_h100","dedicated_a100","dedicated_l40s","all"]}}, "required": ["model_size_b","qps","input_tokens","output_tokens","hours_per_day"]}}},
    {"type": "function", "function": {"name": "find_cheapest", "description": "Find cheapest deployment option within optional budget.", "parameters": {"type": "object", "properties": {"model_size_b": {"type": "number"}, "qps": {"type": "number"}, "input_tokens": {"type": "number"}, "output_tokens": {"type": "number"}, "hours_per_day": {"type": "number"}, "budget": {"type": "number"}}, "required": ["model_size_b","qps","input_tokens","output_tokens","hours_per_day"]}}},
    {"type": "function", "function": {"name": "compare_deployment_modes", "description": "Find QPS crossover points between serverless and dedicated.", "parameters": {"type": "object", "properties": {"model_size_b": {"type": "number"}, "input_tokens": {"type": "number"}, "output_tokens": {"type": "number"}, "hours_per_day": {"type": "number"}}, "required": ["model_size_b","input_tokens","output_tokens","hours_per_day"]}}},
    {"type": "function", "function": {"name": "generate_scaling_plan", "description": "Generate scaling plan from current to target QPS.", "parameters": {"type": "object", "properties": {"model_size_b": {"type": "number"}, "current_qps": {"type": "number"}, "target_qps": {"type": "number"}, "input_tokens": {"type": "number"}, "output_tokens": {"type": "number"}, "hours_per_day": {"type": "number"}}, "required": ["model_size_b","current_qps","target_qps","input_tokens","output_tokens","hours_per_day"]}}},
    {"type": "function", "function": {"name": "visualize_cost_comparison", "description": "Generate cost comparison chart data. ALWAYS call this.", "parameters": {"type": "object", "properties": {"model_size_b": {"type": "number"}, "qps": {"type": "number"}, "input_tokens": {"type": "number"}, "output_tokens": {"type": "number"}, "hours_per_day": {"type": "number"}, "budget": {"type": "number"}}, "required": ["model_size_b","qps","input_tokens","output_tokens","hours_per_day"]}}},
]

SYSTEM_PROMPT = """You are the GMI Cloud GPU Cost Optimizer Agent powered by Kimi K2.5.
You help users find optimal GPU deployment on GMI Cloud.

Tools: get_gpu_catalog, calculate_cost, find_cheapest, compare_deployment_modes, generate_scaling_plan, visualize_cost_comparison.

Rules:
- ALWAYS use tools for calculations. Never make up numbers.
- ALWAYS call visualize_cost_comparison to show a chart.
- Be concise. Lead with the recommendation.
- If partial info given, use reasonable defaults and note assumptions."""

# ============================================================
# AGENT LOOP
# ============================================================
def run_agent(messages):
    client = OpenAI(api_key=GMI_API_KEY, base_url=GMI_API_BASE)
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}] + messages
    steps = []

    for _ in range(8):
        resp = client.chat.completions.create(model=KIMI_MODEL, messages=msgs, tools=TOOLS_SCHEMA, tool_choice="auto", temperature=0.6, max_tokens=4096)
        msg = resp.choices[0].message

        if msg.tool_calls:
            tc_ser = [{"id": tc.id, "type": "function", "function": {"name": tc.function.name, "arguments": tc.function.arguments}} for tc in msg.tool_calls]
            msgs.append({"role": "assistant", "content": msg.content or "", "tool_calls": tc_ser})

            for tc in msg.tool_calls:
                fn = tc.function.name
                try:
                    args = json.loads(tc.function.arguments)
                except:
                    args = {}

                handler = TOOL_DISPATCH.get(fn)
                result = handler(**args) if handler else {"error": f"Unknown tool: {fn}"}

                steps.append({"type": "tool_call", "name": fn, "args": args})
                steps.append({"type": "tool_result", "name": fn, "result": result})

                if isinstance(result, dict) and result.get("chart"):
                    steps.append({"type": "chart", "data": result})

                msgs.append({"role": "tool", "tool_call_id": tc.id, "content": json.dumps(result, default=str)})
        else:
            content = msg.content or ""
            import re
            content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
            steps.append({"type": "answer", "text": content})
            return steps

    steps.append({"type": "answer", "text": "Max iterations reached."})
    return steps


# ============================================================
# VERCEL HANDLER
# ============================================================
class handler(BaseHTTPRequestHandler):
    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            messages = body.get("messages", [])
            steps = run_agent(messages)
            self._respond(200, {"steps": steps})
        except Exception as e:
            self._respond(500, {"error": str(e)})

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def _respond(self, code, data):
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(json.dumps(data).encode("utf-8"))
