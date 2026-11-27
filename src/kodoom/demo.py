"""Public, label-free choice inference for the evaluated Kodoom checkpoint."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

from kodoom.normalize import normalize
from kodoom.training import laya

MODEL_REPO = "Farahani/kodoom"
MODEL_REVISION = "f315b5da129e2b1df55d971ddf2053c3cbfe5282"
MODEL_SUBFOLDER = "laya-full-v1/best"

EXAMPLES = [
    {
        "title": "Persian invoice review",
        "state": "مبلغ فاکتور ۵۰۰۰۰۰ تومان است، اما مبلغ سفارش ۳۰۰۰۰۰ تومان است. "
        "طبق سیاست شرکت، اختلاف مبلغ باید پیش از پرداخت بررسی شود.",
        "question": "اقدام بعدی چیست؟",
        "options": {
            "pay": "پرداخت فوری فاکتور",
            "review": "ارجاع اختلاف مبلغ برای بررسی",
            "delete": "حذف سفارش",
        },
        "expected": "review",
    },
    {
        "title": "Persian support routing",
        "state": "مشتری رمز عبور خود را فراموش کرده و درخواست بازیابی دسترسی دارد.",
        "question": "درخواست به کدام بخش مربوط است؟",
        "options": {
            "billing": "صورتحساب و پرداخت",
            "account": "حساب کاربری و ورود",
            "delivery": "ارسال کالا",
        },
        "expected": "account",
    },
    {
        "title": "English invoice review",
        "state": "The invoice is for 500,000 toman but the order is for 300,000 toman. "
        "Company policy requires reviewing amount discrepancies before payment.",
        "question": "What should happen next?",
        "options": {
            "pay": "Pay the invoice immediately",
            "review": "Refer the amount discrepancy for review",
            "delete": "Delete the order",
        },
        "expected": "review",
    },
]


def choice_input(state: str, question: str, options: Mapping[str, str]):
    """Validate user input and use exactly the training/inference normalizer."""
    if not isinstance(state, str) or not normalize(state):
        raise ValueError("state must contain text")
    if not isinstance(question, str) or not normalize(question):
        raise ValueError("question must contain text")
    if not isinstance(options, Mapping) or len(options) < 2:
        raise ValueError("provide at least two options with unique IDs")
    if any(
        not isinstance(key, str)
        or not key.strip()
        or not isinstance(value, str)
        or not normalize(value)
        for key, value in options.items()
    ):
        raise ValueError("option IDs and descriptions must be non-empty strings")
    return normalize(state), {
        "t": "choice",
        "ins": normalize(question),
        "crit": {key: normalize(value) for key, value in options.items()},
    }


class KodoomDemo:
    """Load only inference assets; use the visitor's login for gated access."""

    def __init__(self, *, device: str = "cpu", cache: Path = Path(".cache/kodoom-demo")):
        import torch
        from huggingface_hub import snapshot_download

        if device not in {"cpu", "cuda"}:
            raise ValueError("device must be 'cpu' or 'cuda'")
        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable; select a GPU runtime or use device='cpu'")
        root = Path(
            snapshot_download(
                MODEL_REPO,
                revision=MODEL_REVISION,
                cache_dir=str(cache),
                allow_patterns=[
                    f"{MODEL_SUBFOLDER}/model.safetensors",
                    f"{MODEL_SUBFOLDER}/rl_agent_config.json",
                    f"{MODEL_SUBFOLDER}/encoder/config.json",
                    f"{MODEL_SUBFOLDER}/tokenizer/*",
                ],
            )
        )
        self.model, self.tokenizer, self.config, self.common = laya.load(
            cache, artifact=root / MODEL_SUBFOLDER
        )
        self.device = torch.device(device)
        self.model.to(self.device).eval()

    def predict(self, state: str, question: str, options: Mapping[str, str]) -> dict:
        """Return one answer and raw temperature-1 probabilities, without labels."""
        import torch

        state, q = choice_input(state, question, options)
        ids, markers, stats, truncation = self.common.build_sequence(
            self.tokenizer,
            state,
            q,
            max_len=1024,
            head_max_len=256,
            return_stats=True,
            return_truncation_stats=True,
        )
        if len(markers) != len(options) or stats["options_distinct"] != len(options):
            raise ValueError("options exceed the input budget; shorten the question/options")
        batch = self.common.collate_items(
            [[{"ids": ids, "markers": markers, "qtype": self.common.QTYPES["choice"]}]],
            self.tokenizer.pad_token_id,
        )
        with torch.inference_mode():
            logits, _ = self.model(**{key: batch[key].to(self.device) for key in laya.FORWARD_KEYS})
            values = logits[0, : len(options)].float().softmax(-1).cpu().tolist()
        probabilities = dict(zip(options, values, strict=True))
        answer = max(probabilities, key=probabilities.get)
        return {
            "answer_id": answer,
            "answer": options[answer],
            "probabilities": probabilities,
            "truncation": truncation,
        }

    def show_examples(self):
        """Print original inputs, expected answers and actual model outputs."""
        for example in EXAMPLES:
            print(f"\n--- {example['title']} ---")
            print(json.dumps(example, ensure_ascii=False, indent=2))
            result = self.predict(example["state"], example["question"], example["options"])
            print("Actual model output:")
            print(json.dumps(result, ensure_ascii=False, indent=2))
