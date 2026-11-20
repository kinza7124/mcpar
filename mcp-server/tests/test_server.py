"""Unit tests with the engine mocked (spec 10.4): validation, limits, job lifecycle, timeout, cancel."""
import asyncio
import json
import math

import pytest
from mcp.client.client import Client

pytestmark = pytest.mark.anyio


def payload(r):
    if r.structured_content is not None:
        return r.structured_content
    return json.loads(r.content[0].text)


async def call(server, name, args):
    async with Client(server.mcp) as c:
        return await c.call_tool(name, args)


async def wait_state(c, jid, states, tries=200):
    st = None
    for _ in range(tries):
        st = payload(await c.call_tool("get_job_status", {"job_id": jid}))
        if st["state"] in states:
            return st
        await asyncio.sleep(0.02)
    return st


async def test_lists_all_tools_resource_prompts(server):
    async with Client(server.mcp) as c:
        tools = {t.name for t in (await c.list_tools()).tools}
        assert tools == {"black_scholes", "price_option", "compute_var", "run_benchmark", "get_job_status",
                         "get_job_result", "cancel_job", "list_jobs", "get_convergence"}
        res = await c.list_resources()
        assert any(str(x.uri) == "mcpar://benchmarks/latest" for x in res.resources)
        prompts = {p.name for p in (await c.list_prompts()).prompts}
        assert {"explain_result", "scaling_report"} <= prompts


async def test_black_scholes_matches_reference_and_parity(server):
    base = {"s0": 100, "strike": 100, "r": 0.05, "sigma": 0.2, "T": 1}
    c = payload(await call(server, "black_scholes", base))
    p = payload(await call(server, "black_scholes", {**base, "style": "put"}))
    assert abs(c["price"] - 10.450583572185565) < 1e-9  # scipy reference (tests/gen_scipy_refs.py)
    assert abs(p["price"] - 5.5735260222569707) < 1e-9
    assert abs(c["price"] - p["price"] - (100 - 100 * math.exp(-0.05))) < 1e-12
    assert abs(c["greeks"]["delta"] - p["greeks"]["delta"] - 1) < 1e-12
    assert c["greeks"]["gamma"] > 0 and "summary" in c
    up = payload(await call(server, "black_scholes", {**base, "s0": 100.01}))
    dn = payload(await call(server, "black_scholes", {**base, "s0": 99.99}))
    assert abs((up["price"] - dn["price"]) / 0.02 - c["greeks"]["delta"]) < 1e-6
    vu = payload(await call(server, "black_scholes", {**base, "sigma": 0.2001}))
    vd = payload(await call(server, "black_scholes", {**base, "sigma": 0.1999}))
    assert abs((vu["price"] - vd["price"]) / 0.0002 - c["greeks"]["vega"]) < 1e-5


async def test_black_scholes_rejects_negative_vol(server):
    r = await call(server, "black_scholes", {"s0": 100, "strike": 100, "r": 0.05, "sigma": -0.2, "T": 1})
    assert r.is_error and "sigma" in r.content[0].text


async def test_price_option_sync_builds_safe_argv(server, tmp_path):
    r = payload(await call(server, "price_option", {"paths": 100000, "ranks": 2, "threads": 3, "seed": 7,
                                                   "variance_reduction": ["antithetic"]}))
    assert r["status"] == "ok" and r["std_error"] == 0.01 and r["reproducibility"]["seed"] == 7
    assert "summary" in r and "±" in r["summary"]
    argv = json.loads((tmp_path / "mpirun.log").read_text().splitlines()[-1])
    assert argv[:2] == ["-np", "2"] and argv[argv.index("--threads") + 1] == "3"
    cfg = json.loads((tmp_path / "jobs" / r["job_id"] / "config.json").read_text())
    assert cfg["sim"]["variance_reduction"] == ["antithetic"] and cfg["sim"]["deterministic"] is True
    for f in ("config.json", "result.json", "stdout.log", "stderr.log", "status.json"):
        assert (tmp_path / "jobs" / r["job_id"] / f).exists(), f


@pytest.mark.parametrize("args,needle", [
    ({"paths": 6e9}, "MCPAR_MAX_PATHS"),
    ({"ranks": 9}, "MCPAR_MAX_RANKS"),
    ({"threads": 0}, "MCPAR_MAX_THREADS"),
    ({"paths": 0}, "positive integer"),
    ({"sigma": -1}, "sigma"),
    ({"option_type": "barrier"}, "requires a barrier"),
    ({"option_type": "european", "barrier": 90}, "european"),
    ({"option_type": "barrier", "barrier": 90, "style": "put"}, "down-and-out calls"),
])
async def test_price_option_limit_and_validation_errors(server, args, needle):
    r = await call(server, "price_option", args)
    assert r.is_error, r
    assert needle in r.content[0].text


async def test_large_request_returns_job_id_then_completes(server):
    async with Client(server.mcp) as c:
        r = payload(await c.call_tool("price_option", {"paths": 5_000_000}))
        assert r["mode"] == "async" and r["job_id"]
        jid = r["job_id"]
        st = await wait_state(c, jid, {"done", "failed"})
        assert st["state"] == "done" and st["progress_estimate"] == 1.0
        res = payload(await c.call_tool("get_job_result", {"job_id": jid}))
        assert res["estimate"] == 10.45
        conv = payload(await c.call_tool("get_convergence", {"job_id": jid}))
        assert len(conv["points"]) == 2 and conv["points"][-1]["abs_error"] is not None
        jobs = payload(await c.call_tool("list_jobs", {"limit": 5}))
        assert jobs["jobs"][0]["job_id"] == jid


async def test_timeout_reported_as_error(server):
    r = await call(server, "price_option", {"paths": 13})  # fake engine sleeps; MAX_RUNTIME_S=2
    assert r.is_error and "timeout" in r.content[0].text


async def test_cancel_running_job(server, monkeypatch):
    monkeypatch.setenv("MCPAR_SYNC_PATHS", "1")
    monkeypatch.setenv("MCPAR_MAX_RUNTIME_S", "60")
    server._manager = None
    async with Client(server.mcp) as c:
        jid = payload(await c.call_tool("price_option", {"paths": 13}))["job_id"]
        assert (await wait_state(c, jid, {"running"}))["state"] == "running"
        out = payload(await c.call_tool("cancel_job", {"job_id": jid}))
        assert out["cancelled"] is True
        assert payload(await c.call_tool("get_job_status", {"job_id": jid}))["state"] == "cancelled"
        again = payload(await c.call_tool("cancel_job", {"job_id": jid}))
        assert again["cancelled"] is False
        err = await c.call_tool("get_job_result", {"job_id": jid})
        assert err.is_error and "cancelled" in err.content[0].text


async def test_engine_failure_surfaces_engine_message(server):
    r = await call(server, "price_option", {"paths": 666})
    assert r.is_error and "simulated engine failure" in r.content[0].text


async def test_unknown_job(server):
    r = await call(server, "get_job_status", {"job_id": "nope"})
    assert r.is_error and "unknown job_id" in r.content[0].text
    r = await call(server, "get_job_status", {"job_id": "../etc"})
    assert r.is_error


async def test_concurrency_limit_queues_jobs(server, monkeypatch):
    monkeypatch.setenv("MCPAR_SYNC_PATHS", "1")
    monkeypatch.setenv("MCPAR_MAX_CONCURRENT_JOBS", "1")
    monkeypatch.setenv("MCPAR_MAX_RUNTIME_S", "60")
    server._manager = None
    async with Client(server.mcp) as c:
        a = payload(await c.call_tool("price_option", {"paths": 13}))["job_id"]
        b = payload(await c.call_tool("price_option", {"paths": 13}))["job_id"]
        await wait_state(c, a, {"running"})
        sb = payload(await c.call_tool("get_job_status", {"job_id": b}))["state"]
        assert sb == "queued"
        await c.call_tool("cancel_job", {"job_id": a})
        await c.call_tool("cancel_job", {"job_id": b})


async def test_compute_var_validation(server):
    r = await call(server, "compute_var", {"assets": [{"s0": 100, "sigma": 0.2}], "weights": [1, 2]})
    assert r.is_error and "weights" in r.content[0].text
    r = await call(server, "compute_var", {"assets": [{"s0": 100, "sigma": 0.2}], "weights": [1],
                                           "confidence": 1.5})
    assert r.is_error and "confidence" in r.content[0].text


async def test_benchmark_validation(server):
    r = await call(server, "run_benchmark", {"kind": "strong", "max_cores": 10_000})
    assert r.is_error and "max_cores" in r.content[0].text


async def test_resource_and_prompts(server):
    async with Client(server.mcp) as c:
        res = await c.read_resource("mcpar://benchmarks/latest")
        body = json.loads(res.contents[0].text)
        assert "tables" in body
        p = await c.get_prompt("explain_result", {"job_id": "abc"})
        assert "abc" in p.messages[0].content.text
