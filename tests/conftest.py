"""Guard the whole suite against accidental live model calls."""
import subprocess
from pathlib import Path

import pytest

from harness.backends import BACKEND_CLASSES


@pytest.fixture(autouse=True)
def block_live_clis(monkeypatch):
    original = subprocess.Popen
    binaries = {backend.cli_binary for backend in BACKEND_CLASSES.values()}

    def guarded(args, *rest, **kwargs):
        executable = kwargs.get("executable") or (args[0] if isinstance(args, (list, tuple)) else args)
        if Path(executable).name in binaries:
            pytest.fail("Model CLI execution is forbidden in offline tests")
        return original(args, *rest, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", guarded)
