"""code/paths.py: Colab defaults, repo fallbacks, environment overrides."""
import importlib
from pathlib import Path

import paths


def test_environment_overrides(monkeypatch, tmp_path):
    monkeypatch.setenv("PLEASURE_WORK_DIR", str(tmp_path / "w"))
    monkeypatch.setenv("PAIN_AXIS_DIR", str(tmp_path / "pa"))
    monkeypatch.setenv("PLEASURE_ADAPTERS_DIR", str(tmp_path / "ad"))
    try:
        p = importlib.reload(paths)
        assert p.WORK_DIR == tmp_path / "w"
        assert p.PAIN_AXIS_DIR == tmp_path / "pa"
        assert p.ADAPTERS_DIR == tmp_path / "ad"
        assert p.THEIR_VECTORS_DIR == tmp_path / "pa" / "results" / "3.2_pain_vectors" / "pain_vectors"
    finally:
        monkeypatch.undo()
        importlib.reload(paths)


def test_repo_default():
    assert paths.PLEASURE_DIR == Path(paths.__file__).resolve().parent.parent or paths.PLEASURE_DIR.exists()
    assert (paths.REPO / "code" / "paths.py").exists()
