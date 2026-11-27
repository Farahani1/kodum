# kodoom

Persian typed-decision models and an evaluation harness for choice, score and
yes/no questions answered with calibrated probabilities, with CPU-friendly
reference models. The project is `kodum`; the Python package/command is `kodoom`.

Dataset development, review/checks, Argilla and dataset releases belong to
`D:\Coding\hf-data`, governed by its `docs/project-plan.md`. Kodum treats the
existing dataset as accepted input and consumes exact version/schema/checksum
pins (current baseline: package 1.0.1, schema 1.0.0). Ongoing data improvements
do not block model implementation. Existing data commands below are retained
for historical reproduction during migration; they are not the active backlog.

The big picture of the whole project is in [docs/project-plan.md](docs/project-plan.md).
The [Oct 8 precompute review](docs/precompute-project-review.md) evaluates the
dataset choices, newer Persian alternatives, community value and the separate
draft-generation, release and training gates. Gemma 3 drafts remain outside the
planned permissive reference-model training mix until a compatible license route
is recorded. Helmo is optional augmentation and is never a benchmark source.
Verify the pinned model input with:

```powershell
kodoom dataset-lock --source D:/Coding/hf-data --selection configs/dataset-baseline.toml
```

This read-only command prints a dataset lock after checking the manifest and
inventory hashes, exact release/schema and selected bilingual tables. The
baseline selects typed-decisions English/Persian train/test; Helmo is optional
and requires a separate explicit selection (its release has train only).
`kodoom.dataset_lock.consume_release` returns raw Records plus that lock for
model pipelines. Its fingerprint includes selections and payload hashes and
excludes the local source path. Unsupported configurations/schema/transport
fail; release upgrades are explicit. Historical quality/license declarations
remain visible alongside the project's recorded consumption acceptance.

The [historical dataset specification](docs/dataset-release-spec.md) records
file formats and the earlier review/provenance contract for migration to hf-data.
The separate [workflow change plan](docs/workflow-change-plan.md) covers the
planned reference/execution notebook split and Colab/Kaggle portability.
[agent.md](agent.md) defines that pipeline and how agents update each stage.
Ideas beyond the current plan are collected in [docs/future-work.md](docs/future-work.md). How our data compares with earlier Persian decision models: [docs/data-comparison.md](docs/data-comparison.md).

## Setup (laptop)

Python 3.11 or newer. CPU only; no GPU or model weights are needed for development.

```
git clone https://github.com/Farahani1/kodum.git
cd kodum
python -m venv .venv
.venv\Scripts\activate          # Windows; on Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## Usage

Every command that depends on the environment takes an explicit profile: `dev` (laptop), `colab-preflight` or `colab` (T4).

```
kodoom info --profile dev                 # show the resolved settings
kodoom validate data/some-records.jsonl   # check records against the schema and source rules
kodoom generate --profile dev             # the five code-labeled Persian skill sets -> <data_dir>/skills (Drive on Colab)
kodoom baseline uniform --data FILE.jsonl --out preds.jsonl   # trivial baselines: uniform, prior, oracle
kodoom score --gold FILE.jsonl --pred preds.jsonl --by task_family   # metrics, calibration, minimal pairs
kodoom calibrate --gold FILE.jsonl --pred preds.jsonl --out calibration.json   # a temperature per question type
kodoom inspect LocalLLaMA/typed-decisions --profile colab-preflight   # structure of a Hugging Face dataset (Colab)
kodoom check --profile dev                # is this machine ready for the profile?
kodoom runs --profile dev                 # runs on disk and what can be resumed
```

## Laya model training

The active full-data fine-tune uses the dedicated [Kaggle training notebook](notebooks/training.ipynb)
on T4 x2. It continues full encoder and decision-head fine-tuning from pinned
Laya-multilingual with balanced English/Persian replay. The tiny CPU training
and resume smoke and the real two-GPU preflight have passed; fresh-session
private checkpoint restore is still required before the main run. Follow
[the operator handoff](docs/training-handoff.md); the historical TPU execution
notebook is a separate translation workflow.

## Colab

Try the released model in the [interactive Colab demo](https://colab.research.google.com/github/Farahani1/kodum/blob/codex/kodoom-colab-demo/notebooks/demo.ipynb).
It includes Persian and English inputs, expected answers, actual model outputs
and an editable request. Accept access on the [Hugging Face model page](https://huggingface.co/Farahani/kodoom)
and sign in with your own read token when prompted. CPU works; a T4 is optional.
The demo is separate from the training and historical notebooks below.

The existing [`notebooks/colab.ipynb`](notebooks/colab.ipynb) mixes historical trials
with current work; run setup and only the cells for your active stage, not Run all.
The Colab free-text gate and Kaggle TPU draft campaign remain historical recipes.
Updating, resuming and Drive storage: [docs/colab.md](docs/colab.md).
The historical resumable Kaggle TPU v5e-8 / Gemma 3 27B bulk draft runner is [`notebooks/execution.ipynb`](notebooks/execution.ipynb);
the complete recipe record is [`notebooks/reference.ipynb`](notebooks/reference.ipynb).
Kaggle setup, verified private HF checkpoints, collaborator resume and review are in
[docs/execution-workflow.md](docs/execution-workflow.md). Training stages and
live Kaggle validation remain pending. The active notebook generates only unreviewed drafts of the approved English scope.

## Layout

| Path | What |
| --- | --- |
| `src/kodoom/config.py`, `src/kodoom/profiles/` | Run profiles (plan: Environments) |
| `src/kodoom/schema.py` | The one decision record, JSONL I/O (plan 1.3) |
| `src/kodoom/sources.py` | Data sources, licenses, test-only and excluded rules (plan 2.1) |
| `src/kodoom/normalize.py` | The Persian normalizer (plan 1.2 step 6) |
| `src/kodoom/jalali.py` | The Jalali calendar: leap years, validity, conversion, weekdays |
| `src/kodoom/generators/` | Code-labeled skill generators with minimal pairs; `templates/*.toml` are the Persian templates (plan 1.1) |
| `src/kodoom/metrics.py`, `evaluation.py`, `predictions.py`, `calibration.py`, `baselines.py` | The scoring harness: metrics, prediction files, `calibration.json`, baselines (plan 3.2, 3.6) |
| `src/kodoom/inspect_hf.py` | `kodoom inspect`: the exact structure of a Hugging Face dataset |
| `src/kodoom/runs.py` | Run directories: crash-safe logs and checkpoints on Drive, resume, registry |
| `src/kodoom/check.py` | `kodoom check`: Drive mounted, free space, GPU, model cache |
| `src/kodoom/cli.py` | The `kodoom` command |
| `notebooks/colab.ipynb` | The thin Colab notebook ([docs/colab.md](docs/colab.md)) |
| `notebooks/execution.ipynb`, `notebooks/reference.ipynb` | Active gate and complete recipe history ([docs/execution-workflow.md](docs/execution-workflow.md)) |
| `src/kodoom/workflow.py`, `src/kodoom/artifacts.py`, `workflows/` | Gate orchestration, provenance and private output bundles |
| `tests/` | Tests; `pytest` runs them all in about a second |

Datasets, checkpoints and run outputs go in `data/`, `runs/` or Drive and are never committed.

## Licenses

- **Code: [0BSD](LICENSE)**, the least restrictive OSI-approved license: use it for any purpose, with no attribution required.
- **This project's own data, [CC0-1.0](LICENSE-DATA)** (public-domain dedication): the generated Persian skill data and the templates that produce it.
- **Data derived from other people's work keeps their license.** For example typed-decisions-fa is a translation of an Apache-2.0 dataset, so it stays Apache-2.0 with attribution. `kodoom.sources` records every source's license and the code enforces which ones may enter training.
- **Supplied Persian translation contributions:** the owner granted Apache-2.0
  for rights they hold, effective Oct 16, 2026. See
  [the translation declaration](TRANSLATION-LICENSE.md). The authoritative
  dataset declaration lives in `D:\Coding\hf-data`; upstream Apache-2.0/MIT
  notices remain applicable. Dataset distribution and model-training eligibility
  are separate decisions.
