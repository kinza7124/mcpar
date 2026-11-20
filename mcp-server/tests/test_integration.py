"""Integration test against the real engine (spec 10.4): 1e6 paths, 2 ranks x 2 threads, BS within 4 s.e."""
import importlib
import os
from pathlib import Path

import pytest
from mcp.client.client import Client

REAL = os.environ.get("MCPAR_REAL_BIN") or str(Path(__file__).resolve().parents[2] / "build" / "cli" / "mcpricer")
pytestmark = [pytest.mark.anyio, pytest.mark.skipif(not Path(REAL).exists(), reason="engine binary not built")]


async def test_real_engine_european_vs_black_scholes(tmp_path, monkeypatch):
    monkeypatch.setenv("MCPAR_BIN", REAL)
    monkeypatch.setenv("MCPAR_JOBS_DIR", str(tmp_path / "jobs"))
    for k in ("MCPAR_MPIRUN", "MCPAR_MPIRUN_ARGS", "MCPAR_SYNC_PATHS", "MCPAR_MAX_RUNTIME_S"):
        monkeypatch.delenv(k, raising=False)
    import server as s
    s = importlib.reload(s)
    s._manager = None
    async with Client(s.mcp) as c:
        r = await c.call_tool("price_option", {"paths": 1_000_000, "ranks": 2, "threads": 2, "seed": 1234})
        assert not r.is_error, r.content[0].text
        res = r.structured_content
        assert res["parallel"]["ranks"] == 2 and res["parallel"]["threads_per_rank"] == 2
        assert abs(res["estimate"] - res["reference"]["value"]) < 4 * res["std_error"]
        bs = (await c.call_tool("black_scholes", {"s0": 100, "strike": 100, "r": 0.05, "sigma": 0.2,
                                                  "T": 1})).structured_content
        assert abs(bs["price"] - res["reference"]["value"]) < 1e-12
        conv = (await c.call_tool("get_convergence", {"job_id": res["job_id"]})).structured_content
        assert conv["points"][-1]["paths"] == 1_000_000
        v = (await c.call_tool("compute_var", {"assets": [{"s0": 100, "mu": 0.07, "sigma": 0.25}],
                                               "weights": [1000], "horizon": 10 / 252, "paths": 1_000_000})).structured_content
        assert v["reference"]["within_ci"] is True
        # A 1e9-path request must return a job_id immediately; cancel it to keep the test short.
        big = (await c.call_tool("price_option", {"paths": 1_000_000_000, "ranks": 2, "threads": 2})).structured_content
        assert big["mode"] == "async" and big["job_id"]
        out = (await c.call_tool("cancel_job", {"job_id": big["job_id"]})).structured_content
        assert out["state"] == "cancelled"
