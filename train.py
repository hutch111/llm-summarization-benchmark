"""Run a controlled baseline vs full fine-tuning vs LoRA experiment."""

import argparse
import gc
import json
import math
import platform
import random
import time
from pathlib import Path

from evaluation import evaluate, markdown_report, save_json


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="google/flan-t5-small")
    p.add_argument("--model-revision", default=None)
    p.add_argument("--dataset", default="knkarthick/dialogsum")
    p.add_argument("--dataset-revision", default=None)
    p.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    p.add_argument("--train-count", type=int, default=32)
    p.add_argument("--eval-count", type=int, default=10)
    p.add_argument("--steps", type=int, default=1, help="Optimizer updates per trained model")
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--source-tokens", type=int, default=256)
    p.add_argument("--target-tokens", type=int, default=64)
    p.add_argument("--full-lr", type=float, default=1e-5)
    p.add_argument("--lora-lr", type=float, default=1e-3)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", type=Path, default=Path("runs/smoke"))
    args = p.parse_args()
    for name in ("train_count", "eval_count", "steps", "batch_size", "source_tokens", "target_tokens", "rank"):
        if getattr(args, name) <= 0:
            p.error(f"--{name.replace('_', '-')} must be positive")
    if min(args.full_lr, args.lora_lr) <= 0 or not all(map(math.isfinite, (args.full_lr, args.lora_lr))):
        p.error("Learning rates must be finite and positive")
    if args.output.exists() and any(args.output.iterdir()):
        p.error("Output directory already contains files; choose a new directory.")
    return args


def prompt(dialogue):
    return "Write a concise factual summary of this dialogue:\n" + dialogue


def parameter_counts(model):
    return {
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }


def choose_device(torch, requested):
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but unavailable.")
    return requested


def load_splits(args, load_dataset):
    dataset = load_dataset(args.dataset, revision=args.dataset_revision)
    train, test = dataset["train"], dataset["test"]
    if args.train_count > len(train) or args.eval_count > len(test):
        raise ValueError("Requested sample size exceeds the available split.")
    return (
        train.shuffle(seed=args.seed).select(range(args.train_count)),
        test.shuffle(seed=args.seed).select(range(args.eval_count)),
        {"train_size": len(train), "test_size": len(test)},
    )


def clean_memory(torch, device):
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    elif device == "mps":
        torch.mps.empty_cache()


def main():
    args = parse_args()
    import torch
    import transformers
    import datasets
    import peft
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, set_seed
    from peft import LoraConfig, TaskType, get_peft_model

    device = choose_device(torch, args.device)
    train, test, split_sizes = load_splits(args, datasets.load_dataset)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.model_revision)
    # Same test records for every method; train/test splits remain separate.
    rows = [{"id": str(item["id"]), "reference": item["summary"], "predictions": {}}
            for item in test]
    args.output.mkdir(parents=True, exist_ok=True)

    def create_model():
        return AutoModelForSeq2SeqLM.from_pretrained(args.model, revision=args.model_revision)

    def batches():
        rng = random.Random(args.seed)
        order = list(range(len(train)))
        while True:
            rng.shuffle(order)
            for offset in range(0, len(order), args.batch_size):
                yield [train[i] for i in order[offset:offset + args.batch_size]]

    def encode_batch(examples):
        features = tokenizer(
            [prompt(x["dialogue"]) for x in examples], padding=True,
            truncation=True, max_length=args.source_tokens, return_tensors="pt",
        )
        targets = tokenizer(
            text_target=[x["summary"] for x in examples], padding=True,
            truncation=True, max_length=args.target_tokens, return_tensors="pt",
        )
        # Ignore target padding in cross-entropy loss.
        labels = targets["input_ids"].masked_fill(targets["attention_mask"].eq(0), -100)
        return {**{key: val.to(device) for key, val in features.items()}, "labels": labels.to(device)}

    def optimize(model, learning_rate):
        model.train()
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad], lr=learning_rate
        )
        losses = []
        iterator = batches()
        if device == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        for _ in range(args.steps):
            batch = encode_batch(next(iterator))
            optimizer.zero_grad(set_to_none=True)
            loss = model(**batch).loss
            value = float(loss.detach().cpu())
            if not math.isfinite(value):
                raise RuntimeError("Non-finite training loss; experiment stopped.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            optimizer.step()
            losses.append(value)
        if device == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        del optimizer
        model.zero_grad(set_to_none=True)
        return {"optimizer_steps": args.steps, "losses": losses, "training_seconds": elapsed}

    def generate(model):
        model.eval()
        result = []
        with torch.inference_mode():
            for item in test:
                encoded = tokenizer(
                    prompt(item["dialogue"]), truncation=True,
                    max_length=args.source_tokens, return_tensors="pt",
                )
                ids = model.generate(
                    **{k: v.to(device) for k, v in encoded.items()},
                    max_new_tokens=args.target_tokens, do_sample=False, num_beams=1,
                )
                result.append(tokenizer.decode(ids[0], skip_special_tokens=True))
        return result

    resources = {}
    resolved_model_commit = None
    for method in ("baseline", "full", "lora"):
        set_seed(args.seed)
        model = create_model()
        if method == "baseline":
            resolved_model_commit = getattr(model.config, "_commit_hash", None)
            model.requires_grad_(False)
        elif method == "lora":
            model = get_peft_model(model, LoraConfig(
                task_type=TaskType.SEQ_2_SEQ_LM, r=args.rank, lora_alpha=args.rank * 2,
                target_modules=["q", "v"], lora_dropout=0.05, bias="none",
            ))
        model.to(device)
        resources[method] = parameter_counts(model)
        if method != "baseline":
            resources[method].update(optimize(model, args.full_lr if method == "full" else args.lora_lr))
        else:
            resources[method].update({"optimizer_steps": 0, "training_seconds": 0.0, "losses": []})
        for row, prediction in zip(rows, generate(model)):
            row["predictions"][method] = prediction
        counts = resources[method]
        counts["trainable_fraction"] = counts["trainable_parameters"] / counts["total_parameters"]
        print(f"{method}: {counts['trainable_parameters']:,}/{counts['total_parameters']:,} trainable")
        del model
        clean_memory(torch, device)

    report = evaluate(rows, seed=args.seed)
    save_json(args.output / "predictions.json", rows)
    save_json(args.output / "metrics.json", report)
    save_json(args.output / "resources.json", resources)
    config = {**vars(args), "output": str(args.output), "resolved_device": device,
              "split_sizes": split_sizes, "python": platform.python_version(),
              "torch": torch.__version__, "transformers": transformers.__version__,
              "datasets": datasets.__version__, "peft": peft.__version__,
              "resolved_model_commit": resolved_model_commit,
              "train_sample_fingerprint": train._fingerprint,
              "test_sample_fingerprint": test._fingerprint}
    save_json(args.output / "manifest.json", config)
    text = markdown_report(report)
    text += "\n## Training resource comparison\n\n"
    text += "| Method | Trainable parameters | Total parameters | Trainable % | Training seconds |\n"
    text += "|---|---:|---:|---:|---:|\n"
    for method, values in resources.items():
        text += (f"| {method} | {values['trainable_parameters']:,} | {values['total_parameters']:,} | "
                 f"{100 * values['trainable_fraction']:.2f}% | {values['training_seconds']:.2f} |\n")
    (args.output / "report.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"Saved results to {args.output}")


if __name__ == "__main__":
    main()
