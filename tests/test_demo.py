import types
from pathlib import Path

import pytest

from kodoom.demo import EXAMPLES, KodoomDemo, choice_input


def test_loading_uses_gated_login_and_only_inference_assets(monkeypatch, tmp_path):
    pytest.importorskip("torch")
    hub = pytest.importorskip("huggingface_hub")
    from kodoom.training import laya

    calls = []
    monkeypatch.setattr(
        hub, "snapshot_download", lambda *args, **kwargs: calls.append(kwargs) or str(tmp_path)
    )
    model = types.SimpleNamespace(to=lambda device: types.SimpleNamespace(eval=lambda: None))
    monkeypatch.setattr(laya, "load", lambda cache, artifact: (model, None, {}, None))
    KodoomDemo(cache=tmp_path)
    assert calls[0]["revision"] == "f315b5da129e2b1df55d971ddf2053c3cbfe5282"
    assert "token" not in calls[0]  # Use the visitor's secure Hugging Face login.
    patterns = calls[0]["allow_patterns"]
    assert all(pattern.startswith("laya-full-v1/best/") for pattern in patterns)
    assert not any("latest" in pattern or "state.pt" in pattern for pattern in patterns)
    assert Path(calls[0]["cache_dir"]) == tmp_path


def test_demo_normalizes_text_but_preserves_option_identity():
    state, q = choice_input("مبلغ ۵۰۰ تومان", "كدام؟", {"۵": "گزينه ۱", "2": "گزینه ۲"})
    assert state == "مبلغ 500 تومان"
    assert q == {"t": "choice", "ins": "کدام؟", "crit": {"۵": "گزینه 1", "2": "گزینه 2"}}


@pytest.mark.parametrize(
    "state,question,options",
    [
        ("", "q", {"a": "A", "b": "B"}),
        ("s", " ", {}),
        ("s", "q", {"a": "A"}),
        ("s", "q", {"a": "A", "b": " "}),
    ],
)
def test_demo_rejects_invalid_inputs(state, question, options):
    with pytest.raises(ValueError):
        choice_input(state, question, options)


def test_examples_have_valid_inputs_and_explicit_expected_answers():
    for example in EXAMPLES:
        choice_input(example["state"], example["question"], example["options"])
        assert example["expected"] in example["options"]


def test_label_free_prediction_preserves_order_and_reports_truncation():
    torch = pytest.importorskip("torch")
    demo = KodoomDemo.__new__(KodoomDemo)
    demo.device = torch.device("cpu")
    demo.tokenizer = types.SimpleNamespace(pad_token_id=0)
    calls = []

    def build_sequence(tokenizer, state, question, **kwargs):
        calls.append((state, question, kwargs))
        return [1, 2, 3], [1, 2], {"options_distinct": 2}, {"state_truncated": True}

    def collate_items(items, pad_id):
        assert "target" not in items[0][0]
        return {
            key: torch.tensor([1])
            for key in ("input_ids", "attention_mask", "marker_pos", "marker_mask", "qtype")
        }

    demo.common = types.SimpleNamespace(
        build_sequence=build_sequence, collate_items=collate_items, QTYPES={"choice": 0}
    )
    demo.model = lambda **kwargs: (torch.tensor([[0.0, 2.0]]), None)
    result = demo.predict("عدد ۲", "کدام؟", {"second": "دو", "first": "یک"})
    assert result["answer_id"] == "first"
    assert list(result["probabilities"]) == ["second", "first"]
    assert sum(result["probabilities"].values()) == pytest.approx(1)
    assert result["truncation"] == {"state_truncated": True}
    assert calls[0][0] == "عدد 2"
    assert calls[0][2]["max_len"] == 1024

    demo.common.build_sequence = lambda *a, **kw: ([1], [0], {"options_distinct": 1}, {})
    with pytest.raises(ValueError, match="input budget"):
        demo.predict("s", "q", {"a": "A", "b": "B"})
