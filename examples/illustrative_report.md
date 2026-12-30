# Illustrative fixture evaluation

**Hand-authored fictional predictions — not model-generated results.**

Examples: **3**

| Method | ROUGE-1 F1 | ROUGE-2 F1 | ROUGE-L F1 |
|---|---:|---:|---:|
| baseline | 0.4938 | 0.2559 | 0.4938 |
| full | 0.9630 | 0.9167 | 0.8148 |
| lora | 0.8936 | 0.7778 | 0.8936 |

Scores measure lexical overlap, not factual accuracy.

## Paired ROUGE-L differences vs. baseline

| Comparison | Mean delta | 95% bootstrap interval |
|---|---:|---:|
| full vs baseline | +0.3210 | [+0.2308, +0.4545] |
| lora vs baseline | +0.3998 | [+0.0543, +0.8333] |

Intervals are descriptive; tiny samples are not reliable evidence of generalization.
