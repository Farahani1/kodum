"""Build the public Colab demo; inference stays in the pinned package."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE_REVISION = "643e2631a0eed70dd4651c16f55a32aaa8351184"
COLAB_URL = (
    "https://colab.research.google.com/github/Farahani1/kodum/"
    "blob/codex/kodoom-colab-demo/notebooks/demo.ipynb"
)


def cell(kind, text):
    result = {"cell_type": kind, "metadata": {}, "source": text.rstrip().splitlines(keepends=True)}
    if kind == "code":
        result.update(execution_count=None, outputs=[])
    return result


def build():
    cells = [
        cell(
            "markdown",
            """# Try Kodoom: Persian and English decisions

Supply **context**, a **question**, and **candidate answers**. Kodoom returns
the selected answer and a probability for every option. You can run the examples
below, then replace the text with your own. This is a choice-scoring model;
it does not write free-form chat answers.

**Start here:**
1. Open [Kodoom on Hugging Face](https://huggingface.co/Farahani/kodoom), sign in,
   and accept the model's access conditions. Access is automatically granted.
2. In Colab, choose **Runtime > Run all**. When prompted, sign in using your own
   Hugging Face **read** token with access to Kodoom. Create one in
   [token settings](https://huggingface.co/settings/tokens).
3. The default **CPU** runtime works. A **T4 GPU** is optional: choose it in
   **Runtime > Change runtime type**, then set `DEVICE = "cuda"` below before running.

The first run downloads approximately 1.3 GB of weights and may take several
minutes. No Drive mount, training data or paid API is required. Enter tokens
only into the hidden login prompt. Don't put them in code cells or shared outputs.

راهنما: سلول ها را به ترتیب اجرا کنید، سپس متن، پرسش و گزینه های بخش آخر را تغییر دهید.
""",
        ),
        cell(
            "markdown",
            """## 1. Install the pinned inference code

This installs the demo at a fixed code revision and preserves Colab's existing
PyTorch installation. Inference uses the evaluated `laya-full-v1/best` checkpoint,
also pinned to a fixed revision. The upstream Laya code is pinned and checked
against its SHA-256 before execution.
""",
        ),
        cell(
            "code",
            f'''import subprocess
import sys

CODE_REVISION = "{CODE_REVISION}"
subprocess.run(
    [
        sys.executable,
        "-m",
        "pip",
        "-q",
        "install",
        "transformers>=4.56,<5",
        "huggingface_hub>=0.34,<1",
        "safetensors>=0.4",
        "git+https://github.com/Farahani1/kodum.git@" + CODE_REVISION,
    ],
    check=True,
)
''',
        ),
        cell(
            "markdown",
            "## 2. Sign in securely\n\n"
            "Use your own read token after accepting access on the model page.\n",
        ),
        cell(
            "code",
            "from getpass import getpass\n\nfrom huggingface_hub import login\n\n"
            'login(token=getpass("Hugging Face read token: "), add_to_git_credential=False)\n',
        ),
        cell(
            "markdown",
            """## 3. Load Kodoom

`cpu` runs without a GPU. Set `cuda` explicitly only after selecting a GPU runtime.
Only inference files are downloaded; training/resume checkpoints are excluded.
""",
        ),
        cell(
            "code",
            """from kodoom.demo import MODEL_REPO, MODEL_REVISION, KodoomDemo

DEVICE = "cpu"  # Change to "cuda" for an explicitly selected GPU runtime.
demo = KodoomDemo(device=DEVICE)
print("Loaded:", MODEL_REPO, MODEL_REVISION, "on", DEVICE)
""",
        ),
        cell(
            "markdown",
            """## 4. Example inputs and outputs

These short examples were written for this demo and are not benchmark results.
The cell prints each full input, its **expected** answer, and the **actual model
output**, including probabilities. Expected answers describe the scenario;
they are not a promise that Kodoom will choose correctly.

- **Persian invoice:** مبلغ فاکتور ۵۰۰۰۰۰ تومان است، اما مبلغ سفارش ۳۰۰۰۰۰ تومان است.
  اختلاف باید پیش از پرداخت بررسی شود. Question: اقدام بعدی چیست؟
  Expected: `review` (ارجاع اختلاف مبلغ برای بررسی).
- **Persian support:** مشتری رمز عبور خود را فراموش کرده و درخواست بازیابی دسترسی دارد.
  Question: درخواست به کدام بخش مربوط است؟
  Expected: `account` (حساب کاربری و ورود).
- **English invoice:** The invoice is for 500,000 toman but the order is for
  300,000 toman. Policy requires reviewing discrepancies before payment.
  Question: What should happen next?
  Expected: `review` (Refer the amount discrepancy for review).

The output has `answer_id`, the selected option's `answer` text,
`probabilities` keyed by your option IDs, and `truncation` metadata.
Run the next cell to see the actual values for all three examples.
""",
        ),
        cell("code", "demo.show_examples()\n"),
        cell(
            "markdown",
            """## 5. Try your own input

Edit `STATE`, `QUESTION` and `OPTIONS`, then rerun this cell as often as you like.
Keep option IDs unique and provide at least two options. IDs remain unchanged;
the context, question and descriptions use the same Persian normalization as
training and evaluation. Persian and English text both work.
""",
        ),
        cell(
            "code",
            """import json

STATE = "مشتری رمز عبور خود را فراموش کرده و درخواست بازیابی دسترسی دارد."
QUESTION = "درخواست به کدام بخش مربوط است؟"
OPTIONS = {
    "billing": "صورتحساب و پرداخت",
    "account": "حساب کاربری و ورود",
    "delivery": "ارسال کالا",
}

result = demo.predict(STATE, QUESTION, OPTIONS)
print(json.dumps(result, ensure_ascii=False, indent=2))
""",
        ),
        cell(
            "markdown",
            """## Reading the results

Probabilities use **temperature 1** and are not calibrated for your application.
The model scores the supplied options, so its answer depends on how you phrase
them. It cannot select an answer you did not supply. To test yes/no conditions,
provide two explicit choices; to test a level, provide the level descriptions
as choices. This notebook uses the same choice interface as the published
comparison, rather than native yes/no or score heads.

The input budget is **1,024 tokens total**, including at most **256 tokens for
the question and options**. Inspect `truncation` if the context is long and keep
decisive evidence short. Shorten the question/options if they exceed the budget.

If loading says **401/403**, accept model access on Hugging Face, check that your
token can read Kodoom, rerun the login cell, then rerun loading. If you selected
`cuda` without a GPU, switch to `cpu` or select a GPU runtime. For memory issues,
restart the runtime and run once from the top.

See the [model card](https://huggingface.co/Farahani/kodoom) for measured results,
scope and licensing. Model weights are Apache-2.0; the kodoom package is 0BSD.
""",
        ),
    ]
    for index, item in enumerate(cells):
        item["id"] = f"demo-{index + 1}"
    return {
        "cells": cells,
        "metadata": {
            "colab": {"name": "Try Kodoom.ipynb", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


if __name__ == "__main__":
    (ROOT / "notebooks/demo.ipynb").write_text(
        json.dumps(build(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
