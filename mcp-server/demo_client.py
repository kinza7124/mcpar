#!/usr/bin/env python3
"""Scripted MCP demo session: launches server.py over **stdio** (exactly as Claude Desktop would),
calls the tools a user's natural-language requests map to, and writes the transcript to docs/demo.md.

  make mcp-demo      (or: MCPAR_BIN=build/cli/mcpricer .venv/bin/python mcp-server/demo_client.py)
"""
import asyncio
import json
import os
import sys
import time
from pathlib import Path

from mcp.client.client import Client
from mcp.client.stdio import StdioServerParameters

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "docs" / "demo.md"

STEPS = [
    ("What's the Black-Scholes price and delta of a 1-year ATM call, S=100, r=5%, vol=20%?",
     "black_scholes", {"s0": 100, "strike": 100, "r": 0.05, "sigma": 0.2, "T": 1, "style": "call"}),
    ("Now price the same call by Monte Carlo with 10 million paths on 2 MPI ranks x 2 threads, using antithetic "
     "and control variates.", "price_option",
     {"paths": 10_000_000, "ranks": 2, "threads": 2, "seed": 42, "variance_reduction": ["antithetic", "control_variate"]}),
    ("Run it again with 4 ranks x 1 thread. Is the answer the same?", "price_option",
     {"paths": 10_000_000, "ranks": 4, "threads": 1, "seed": 42, "variance_reduction": ["antithetic", "control_variate"]}),
    ("And with 1 rank x 4 threads?", "price_option",
     {"paths": 10_000_000, "ranks": 1, "threads": 4, "seed": 42, "variance_reduction": ["antithetic", "control_variate"]}),
    ("Price a 12-date arithmetic Asian call (K=100) with the geometric control variate, 4 million paths.",
     "price_option", {"option_type": "asian", "steps": 12, "paths": 4_000_000, "ranks": 2, "threads": 2,
                      "variance_reduction": ["control_variate"]}),
    ("What's the 10-day 99% VaR and Expected Shortfall of 200 EQ1 @150 (vol 30%), 500 EQ2 @80 (vol 22%) and "
     "400 BOND @100 (vol 5%), correlations 0.6 / -0.2 / -0.1?", "compute_var",
     {"assets": [{"name": "EQ1", "s0": 150, "mu": 0.08, "sigma": 0.30}, {"name": "EQ2", "s0": 80, "mu": 0.06, "sigma": 0.22},
                 {"name": "BOND", "s0": 100, "mu": 0.03, "sigma": 0.05}],
      "weights": [200, 500, 400], "correlation": [[1, 0.6, -0.2], [0.6, 1, -0.1], [-0.2, -0.1, 1]],
      "horizon": 10 / 252, "confidence": 0.99, "paths": 10_000_000, "ranks": 2, "threads": 2}),
    ("Price that European call with a billion paths.", "price_option",
     {"paths": 1_000_000_000, "ranks": 2, "threads": 4, "variance_reduction": ["antithetic", "control_variate"]}),
    ("Try 10 billion paths on 16 ranks.", "price_option", {"paths": 10_000_000_000, "ranks": 16}),
]


def fence(obj, limit=2500):
    s = json.dumps(obj, indent=2)
    if len(s) > limit:
        s = s[:limit] + "\n  ... (truncated)"
    return f"```json\n{s}\n```"


async def main():
    env = dict(os.environ)
    env.setdefault("MCPAR_BIN", str(REPO / "build" / "cli" / "mcpricer"))
    env.setdefault("MCPAR_JOBS_DIR", str(REPO / "jobs"))
    params = StdioServerParameters(command=sys.executable, args=[str(REPO / "mcp-server" / "server.py")], env=env)
    lines = ["# MCP demo transcript", "",
             f"Recorded {time.strftime('%Y-%m-%d %H:%M')} by `mcp-server/demo_client.py`: an MCP client connected to "
             "`server.py` over **stdio** (the same transport Claude Desktop / Claude Code use). Each step shows the "
             "user's natural-language request, the tool call an LLM client makes for it, and the server's real "
             "response from the engine (WSL2, i5-1135G7).", ""]
    async with Client(params) as c:
        tools = (await c.list_tools()).tools
        lines += ["## Tools exposed", "", "| tool | description |", "|---|---|"]
        lines += [f"| `{t.name}` | {(t.description or '').strip().splitlines()[0]} |" for t in tools]
        lines += ["", "Resource: `mcpar://benchmarks/latest`. Prompts: `explain_result`, `scaling_report`.", ""]
        big_job = None
        for i, (ask, tool, args) in enumerate(STEPS, 1):
            t0 = time.perf_counter()
            r = await c.call_tool(tool, args)
            dt = time.perf_counter() - t0
            body = r.structured_content if r.structured_content is not None else r.content[0].text
            lines += [f"## {i}. \"{ask}\"", "", f"**Tool call** `{tool}`", fence(args, 1200), "",
                      f"**Response** ({'error' if r.is_error else 'ok'}, {dt:.2f} s round trip)"]
            if isinstance(body, dict):
                show = {k: v for k, v in body.items() if k not in ("environment", "model", "option")}
                lines += [f"> {body.get('summary', '')}", "", fence(show)]
                if body.get("mode") == "async":
                    big_job = body["job_id"]
            else:
                lines += [f"> {body}"]
            lines.append("")
        if big_job:
            await asyncio.sleep(3)
            st = (await c.call_tool("get_job_status", {"job_id": big_job})).structured_content
            lines += ["## 9. \"How is the billion-path job doing?\"", "", "**Tool call** `get_job_status`",
                      fence({"job_id": big_job}), "", f"> {st['summary']}", "", fence(st)]
            while st["state"] in ("queued", "running"):
                await asyncio.sleep(2)
                st = (await c.call_tool("get_job_status", {"job_id": big_job})).structured_content
            res = (await c.call_tool("get_job_result", {"job_id": big_job})).structured_content
            lines += ["", "## 10. \"Show me the result.\"", "", "**Tool call** `get_job_result`", "",
                      f"> {res.get('summary')}", "",
                      fence({k: res[k] for k in ("estimate", "std_error", "ci95", "reference", "variance_reduction",
                                                 "parallel", "timing", "reproducibility") if k in res})]
            conv = (await c.call_tool("get_convergence", {"job_id": big_job})).structured_content
            lines += ["", "## 11. \"How did the error shrink with more paths?\"", "", "**Tool call** `get_convergence`", "",
                      f"> {conv['summary']}", "", "| paths | estimate | std error | abs error vs BS |", "|---:|---:|---:|---:|"]
            lines += [f"| {p['paths']:.3g} | {p['estimate']:.6f} | {p['std_error']:.2e} | {p['abs_error']:.2e} |"
                      for p in conv["points"]]
        p = await c.get_prompt("explain_result", {"job_id": big_job or "<job>"})
        lines += ["", "## Prompt template `explain_result`", "", "> " + p.messages[0].content.text]
        res = await c.read_resource("mcpar://benchmarks/latest")
        body = json.loads(res.contents[0].text)
        lines += ["", "## Resource `mcpar://benchmarks/latest`", "",
                  f"Tables available: {', '.join(body['tables'])}; headline:", fence(body.get("headline", {}), 1500)]
    OUT.write_text("\n".join(lines) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    asyncio.run(main())
