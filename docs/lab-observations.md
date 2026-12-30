# Course-lab observations

**Completed:** December 30, 2026  
**Course:** DeepLearning.AI, [Generative AI with Large Language Models — Lab 2](https://www.deeplearning.ai/courses/generative-ai-with-llms/lesson/oo08qq/lab-2---fine-tune-a-generative-ai-model-for-dialogue-summarization)

The hosted notebook completed its 33 substantive cells, including one-step examples of full fine-tuning and LoRA training and comparisons of course-supplied checkpoints. The checkpoint models were already fully trained by the course provider. Larger-set ROUGE results used precomputed course predictions; they were not obtained by a new full-dataset inference run.

## Larger course prediction-set comparison

| Model | ROUGE-1 | ROUGE-2 | ROUGE-L | ROUGE-Lsum |
|---|---:|---:|---:|---:|
| Original FLAN-T5 | 0.233416 | 0.076040 | 0.201455 | 0.201459 |
| Full fine-tuned | 0.421613 | 0.180354 | 0.338444 | 0.338357 |
| LoRA / PEFT | 0.408106 | 0.163326 | 0.325071 | 0.324895 |

LoRA gained 17.47 percentage points in ROUGE-1 over the original model and trailed the full fine-tuned model by 1.35 percentage points.

## Final live evaluation on ten held-out dialogues

| Model | ROUGE-1 | ROUGE-2 | ROUGE-L | ROUGE-Lsum |
|---|---:|---:|---:|---:|
| Lab comparison model | 0.229018 | 0.078376 | 0.185073 | 0.187881 |
| Supplied full fine-tuned checkpoint | 0.410266 | 0.178406 | 0.297702 | 0.298737 |
| Supplied LoRA checkpoint | 0.372535 | 0.121388 | 0.276206 | 0.275813 |

**Caveat:** the lab updates the original model during one-step full training and later adds LoRA layers before its final live comparison. The live comparison-model scores are therefore not a clean untouched zero-shot baseline. This was corrected by fresh model loads in the standalone design.

## Resource observations

- FLAN-T5-base: 247,577,856 parameters.
- LoRA model: 3,538,944 of 251,116,800 parameters trainable (1.41%).
- Full model checkpoint weight file: 990,408,885 bytes.
- LoRA adapter weight file: 14,208,525 bytes (approximately 69.7 times smaller than the full checkpoint file).

The adapter is not a standalone model: it requires the base weights. Weight-file size is distinct from total training and inference memory, and the one-step demonstrations do not establish converged model quality.

The course notebook and checkpoint weights are not part of this repository. Results are aggregate observations of the completed lab, separate from this repository's independent experiments.
