# LLM Summarization Benchmark

**A controlled comparison of zero-shot summarization, full fine-tuning, and parameter-efficient fine-tuning (LoRA/PEFT).**

![Python](https://img.shields.io/badge/Python-3.10--3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Training-EE4C2C?logo=pytorch&logoColor=white)
![Hugging%20Face](https://img.shields.io/badge/Hugging%20Face-FLAN--T5-FFD21E)
![Tests](https://github.com/hutch111/llm-summarization-benchmark/actions/workflows/ci.yml/badge.svg)

## Why this project?

Fine-tuning can improve a language model's output, but updating every parameter can be costly. This project investigates the trade-off between summary quality and trainable model size, with repeatable inference, a shared held-out evaluation set, transparent ROUGE scoring, and paired comparisons.

The project was inspired by a DeepLearning.AI course lab completed on December 30, 2026. It is a separately written portfolio implementation, not the course notebook or an upload of its checkpoints.

### Observed course-lab result

The lab evaluated supplied trained checkpoints using a course-provided results dataset. The standalone benchmark in this repository uses its own training and evaluation implementation.

| Approach | Course ROUGE-1 | Course ROUGE-2 | Course ROUGE-L |
|---|---:|---:|---:|
| Original FLAN-T5 | 0.2334 | 0.0760 | 0.2015 |
| Full fine-tuning | **0.4216** | **0.1804** | **0.3384** |
| LoRA / PEFT | 0.4081 | 0.1633 | 0.3251 |

On that evaluation, LoRA reached approximately **96.8% of the full model's ROUGE-1 score**, with **1.41% of its adapted model parameters trainable**. These are course-lab observations, not freshly measured results from the standalone implementation. See [the lab observations and limitations](docs/lab-observations.md) for the exact methodology.

### Standalone benchmark: independently runtime-tested

A [GitHub Actions CPU smoke run](https://github.com/hutch111/llm-summarization-benchmark/actions/runs/52759867420) completed the independent baseline, full fine-tuning and LoRA paths with FLAN-T5-small, one update each, 4 training records and 2 test records.

| Method | Trainable parameters | Trainable share | ROUGE-1 F1 |
|---|---:|---:|---:|
| Frozen baseline | 0 | 0.00% | 0.0286 |
| Full | 76,961,152 | 100.00% | 0.0286 |
| LoRA | 344,064 | 0.45% | 0.0286 |

The run confirms that the pipeline works; its tiny evaluation and unchanged scores are **not evidence of model-quality improvement**. See [verified run details](docs/standalone-smoke-test.md) and the linked aggregate artifact for timings and metrics.

## Architecture

```mermaid
flowchart TD
    A[DialogSum dataset] --> B[Fixed training subset]
    A --> C[Held-out test subset]
    M[Pretrained FLAN-T5] --> Z[Frozen baseline]
    M --> F[Fresh full model]
    M --> L[Fresh LoRA model]
    B --> F
    B --> L
    C --> Z
    C --> F
    C --> L
    Z --> E[Aligned predictions]
    F --> E
    L --> E
    E --> R[ROUGE F1 and paired deltas]
    E --> S[Resource and run manifest]
```

- **Fair comparison:** all methods generate summaries for the same test records. Each tuned variant starts with fresh pretrained weights.
- **Full fine-tuning:** optimize every model parameter.
- **LoRA:** freeze the base and optimize low-rank attention adapters.
- **Evaluation:** deterministic word-token ROUGE-1, ROUGE-2, ROUGE-L macro-F1; paired bootstrap intervals for ROUGE-L differences over baseline.
- **Efficiency:** record trainable/total parameters, optimizer steps, loss, and measured training duration.
- **Reproducibility:** configuration manifest, seed, held-out record IDs, sample fingerprints and software versions.
- **Privacy:** outputs stay local by default; no API key, user records, course source files, or model weights are committed.

## Get started

### 1. Evaluate immediately — no GPU, API key, or ML dependencies

```bash
git clone https://github.com/hutch111/llm-summarization-benchmark.git
cd llm-summarization-benchmark
python evaluation.py --input examples/illustrative_predictions.json --output runs/demo
python -m unittest discover -s tests -v
```

This evaluates **three deliberately fictional, hand-authored example predictions**, not model-generated results. A reproduced fixture report is available at [examples/illustrative_report.md](examples/illustrative_report.md).

### 2. Train three real model variants

Use Python 3.10–3.12 in a virtual environment. Install a [PyTorch build appropriate for your device](https://pytorch.org/get-started/locally/) first, then install the remaining dependencies.

```bash
python -m venv .venv
# macOS/Linux: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python train.py --device auto --model google/flan-t5-small --train-count 32 --eval-count 10 --steps 1 --output runs/smoke
```

The default is a **smoke test**, not a converged fine-tuned model. This step needs network access to download public Hugging Face model and dataset assets and enough memory for model training. CUDA is auto-detected; CPU works for smaller experiments, although slower. Apple MPS is available as an explicit experimental option.

### 3. Scale the experiment

For a CUDA-capable environment, run a longer experiment with more training and test records. Adjust batch size and sequence length to fit memory.

```bash
python train.py --device cuda --model google/flan-t5-base --train-count 512 --eval-count 100 --steps 100 --batch-size 2 --rank 32 --output runs/extended
```

For repeatability across dates, specify `--model-revision` and `--dataset-revision` with exact commit IDs. Use a new output directory for each run to prevent overwriting prior results.

Or open [the Jupyter walkthrough](notebooks/benchmark_walkthrough.ipynb) for a more guided experience.

## What the benchmark saves

| Output | Purpose |
|---|---|
| `metrics.json` | Mean lexical scores and paired deltas |
| `report.md` | Readable evaluation and resource comparison |
| `resources.json` | Parameter counts, losses, steps, and training-only timing |
| `manifest.json` | Run configuration and software/sample metadata |
| `predictions.json` | Aligned predictions and references for qualitative inspection |

The evaluator can also score other models' predictions from JSON using the same reference set.

## Repository structure

```
evaluation.py                Dependency-free ROUGE + report generation
train.py                     Actual model training / inference pipeline
requirements.txt             ML dependencies
examples/                    Synthetic fixture + verified evaluation output
notebooks/                   Guided notebook
tests/                       Automated unit tests
docs/                        Course observations + independently verified smoke run
.github/workflows/           Unit tests and real-model CPU smoke run
```

## Validation and limitations

- The standalone evaluator, CLI and **17 unit tests** ran successfully in a clean Python environment.
- The real-model CPU smoke run also passed on GitHub Actions after pinning compatible pandas 2.3.3. The local environment was used for the dependency-free checks, while GitHub's runner verified actual model inference, both tuning paths, evaluation and result export. [Evaluation CI](https://github.com/hutch111/llm-summarization-benchmark/actions/runs/52759867395) · [Real-model CI](https://github.com/hutch111/llm-summarization-benchmark/actions/runs/52759867420).
- Independent evaluation uses word tokens without stemming and does not implement ROUGE-Lsum, so its numbers are not directly interchangeable with the course's stemming/aggregation settings.
- ROUGE is a lexical similarity measure, not a factuality or semantic-correctness guarantee. Perform human review and retain paired example-level analysis.
- Small samples and short training budgets are demonstrations. Use multiple seeds, more updates and a larger held-out sample before drawing strong conclusions.
- The public project includes independent implementation and aggregate observations only. Artifacts from runs are excluded by default.

## Sources and attribution

- [DeepLearning.AI — Generative AI with Large Language Models](https://www.deeplearning.ai/courses/generative-ai-with-llms)
- [Google FLAN-T5 small](https://huggingface.co/google/flan-t5-small) / [base](https://huggingface.co/google/flan-t5-base)
- [DialogSum dataset](https://huggingface.co/datasets/knkarthick/dialogsum)
- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- [ROUGE: A Package for Automatic Evaluation of Summaries](https://aclanthology.org/W04-1013/)

Portfolio project developed with AI-assisted implementation and testing. Course artifacts, model weights, and dataset records are not distributed. Third-party models and data retain their respective licenses.
