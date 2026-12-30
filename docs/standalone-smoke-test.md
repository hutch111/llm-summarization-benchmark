# Verified standalone run

**Date:** December 30, 2026  
**GitHub Actions:** [Real-model CPU smoke run #52759867420](https://github.com/hutch111/llm-summarization-benchmark/actions/runs/52759867420) — passed  
**Commit:** [0c3de88](https://github.com/hutch111/llm-summarization-benchmark/commit/0c3de88498500b711b040753c8da11b8cfdd7358)  
**Aggregate artifact:** [metrics, resource report and manifest](https://github.com/hutch111/llm-summarization-benchmark/actions/runs/52759867420/artifacts/18243424592)

This is a fresh execution of the standalone code, separate from the DeepLearning.AI course lab.

## Configuration

- Model: google/flan-t5-small
- Dataset: knkarthick/dialogsum
- CPU runner, Python 3.11, PyTorch 2.5.1 CPU
- 4 training records and 2 held-out test records
- Seed 42; batch size 1; one optimizer step per trained variant
- Source token limit 128, target token limit 32; LoRA rank 8
- Scoring: dependency-free macro-average ROUGE F1 without stemming

## Observed results from the workflow log

| Method | ROUGE-1 F1 | ROUGE-2 F1 | ROUGE-L F1 |
|---|---:|---:|---:|
| Frozen baseline | 0.0286 | 0.0000 | 0.0286 |
| Full fine-tuning | 0.0286 | 0.0000 | 0.0286 |
| LoRA / PEFT | 0.0286 | 0.0000 | 0.0286 |

| Method | Trainable parameters | Total parameters | Trainable % | Training time |
|---|---:|---:|---:|---:|
| Frozen baseline | 0 | 76,961,152 | 0.00% | 0.00 s |
| Full fine-tuning | 76,961,152 | 76,961,152 | 100.00% | 0.53 s |
| LoRA / PEFT | 344,064 | 77,305,216 | 0.45% | 0.13 s |

## Interpretation

All three end-to-end execution paths worked: dataset preparation, model initialization, baseline inference, full optimization, LoRA optimization, prediction alignment, metric calculation, and aggregate artifact export.

The observed training times measure only the optimization loop under this run's conditions, not overall wall-clock training/deployment cost. The unchanged low lexical scores are expected to be uninformative with only two evaluation records and one optimizer step; **this run does not establish a quality improvement or a general speedup**. Longer training, a representative held-out set and multiple seeds are needed.

## Engineering issue resolved

The first CI smoke run revealed incompatibility between the CSV loader in datasets 2.17.0 and the newest pandas API (the legacy verbose argument was rejected). Pinning pandas 2.3.3 resolved the error; the real-model workflow and evaluation tests both passed after the fix.
