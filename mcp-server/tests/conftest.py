import importlib
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def server(tmp_path, monkeypatch):
    """Fresh server module wired to the fake engine/mpirun and a temp jobs dir."""
    monkeypatch.setenv("MCPAR_BIN", str(HERE / "fake_engine.py"))
    monkeypatch.setenv("MCPAR_MPIRUN", str(HERE / "fake_mpirun.py"))
    monkeypatch.setenv("MCPAR_MPIRUN_ARGS", "")
    monkeypatch.setenv("MCPAR_JOBS_DIR", str(tmp_path / "jobs"))
    monkeypatch.setenv("FAKE_MPIRUN_LOG", str(tmp_path / "mpirun.log"))
    monkeypatch.setenv("MCPAR_SYNC_PATHS", "1000000")
    monkeypatch.setenv("MCPAR_MAX_RUNTIME_S", "2")
    import server as s
    s = importlib.reload(s)
    s._manager = None
    yield s
