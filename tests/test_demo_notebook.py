import ast
import json
import re
import sys
import types
from pathlib import Path

from scripts.build_demo_notebook import CODE_REVISION, COLAB_URL, build

ROOT = Path(__file__).resolve().parents[1]


def test_public_notebook_matches_builder_and_has_no_saved_outputs():
    notebook = json.loads((ROOT / "notebooks/demo.ipynb").read_text(encoding="utf-8"))
    assert notebook == build()
    assert re.fullmatch("[0-9a-f]{40}", CODE_REVISION)
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            assert cell["outputs"] == [] and cell["execution_count"] is None
            tree = ast.parse("".join(cell["source"]))
            assert not any(isinstance(n, (ast.FunctionDef, ast.ClassDef)) for n in ast.walk(tree))
    assert "notebooks/demo.ipynb" in COLAB_URL
    assert COLAB_URL in (ROOT / "docs/huggingface/README.md").read_text(encoding="utf-8")


def test_run_all_waits_for_login_then_loads_and_runs_examples(monkeypatch):
    events = []
    monkeypatch.setattr("subprocess.run", lambda *a, **kw: events.append("install"))
    monkeypatch.setattr("getpass.getpass", lambda prompt: "fixture-read-token")

    def login(token, add_to_git_credential):
        assert token == "fixture-read-token"
        assert add_to_git_credential is False
        events.append("login")

    class FakeDemo:
        def __init__(self, device):
            assert events[-1] == "login" and device == "cpu"
            events.append("load")

        def show_examples(self):
            events.append("examples")

        def predict(self, state, question, options):
            assert state and question and len(options) >= 2
            events.append("custom-input")
            return {"answer_id": "account", "probabilities": {"account": 1.0}}

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(login=login))
    monkeypatch.setitem(
        sys.modules,
        "kodoom.demo",
        types.SimpleNamespace(KodoomDemo=FakeDemo, MODEL_REPO="fixture", MODEL_REVISION="a" * 40),
    )
    namespace = {}
    for cell in build()["cells"]:
        if cell["cell_type"] == "code":
            exec("".join(cell["source"]), namespace)
    assert events == ["install", "login", "load", "examples", "custom-input"]
