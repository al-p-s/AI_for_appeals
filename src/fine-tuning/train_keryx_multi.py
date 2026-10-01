import json
import argparse
import torch
import random
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
from transformers import AutoModelForSequenceClassification
import os
import time
from pathlib import Path

# Project root: AI_for_appeals/
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "sets_to_learn" / "dataset_1340_G.json"
DEFAULT_CATS2_PATH = PROJECT_ROOT / "data" / "classifier" / "cats2.json"
DEFAULT_USER2_PATH = PROJECT_ROOT / "models" / "USER2-base"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "experiments" / "hpc_experiment" / "models" / "baseline"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "experiments" / "hpc_experiment" / "results"

BATCH_SIZE = 16
MAX_LEN = 256

LEVEL_CONFIG = {
    2: {"epochs": 5, "lr": 2e-5, "n_neg": 20},
    3: {"epochs": 5, "lr": 2e-5, "n_neg": 15},
    4: {"epochs": 5, "lr": 1e-5, "n_neg": 12},
}

def set_seed(seed=42):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def compute_cls_accuracy(records, model, tokenizer, level, device, name_by_l2_code, l2_candidates=None):
    model.eval()
    correct = 0
    total = 0
    jaccard_sum = 0.0
    partial_correct = 0

    with torch.no_grad():
        for r in records:
            if level == 2:
                candidates = l2_candidates
                if not candidates:
                    continue
                total += 1
                true_codes = {s.split(" ")[0] for s in r["true_l2"]}
                n = len(true_codes)
                scores = []
                for c in candidates:
                    enc = tokenizer(r["summary"], c["name"],
                                    return_tensors="pt", truncation=True, max_length=MAX_LEN).to(device)
                    scores.append(model(**enc).logits[0, 0].item())
                top_n = {candidates[i]["code"] for i in sorted(range(len(scores)), key=lambda x: -scores[x])[:n]}
                if top_n == true_codes:
                    correct += 1
                jaccard_sum += len(top_n & true_codes) / len(top_n | true_codes)
                if top_n & true_codes:
                    partial_correct += 1

            elif level == 3:
                record_correct = True
                has_valid = False
                record_jaccard = 0.0
                record_jaccard_count = 0
                record_partial_count = 0
                record_partial_hit = 0
                for true_l2_str in r["true_l2"]:
                    l2_parts = true_l2_str.split(" ", 1)
                    l2_code = l2_parts[0]
                    l2_name = l2_parts[1] if len(l2_parts) > 1 else l2_parts[0]
                    prefix = l2_name + " → "
                    candidates = r.get("candidates_l3", {}).get(l2_code, [])
                    if not candidates:
                        continue
                    has_valid = True
                    true_codes = {
                        s.split(" ")[0] for s in r["true_l3"]
                        if s.split(" ")[0].startswith(".".join(l2_code.split(".")[:2]))
                    }
                    n = len(true_codes)
                    scores = []
                    for c in candidates:
                        enc = tokenizer(r["summary"], prefix + c["name"],
                                        return_tensors="pt", truncation=True, max_length=MAX_LEN).to(device)
                        scores.append(model(**enc).logits[0, 0].item())
                    top_n = {candidates[i]["code"] for i in sorted(range(len(scores)), key=lambda x: -scores[x])[:n]}
                    if top_n != true_codes:
                        record_correct = False
                    record_partial_count += 1
                    if top_n & true_codes:
                        record_partial_hit += 1
                    if true_codes | top_n:
                        record_jaccard += len(top_n & true_codes) / len(top_n | true_codes)
                        record_jaccard_count += 1
                if has_valid:
                    total += 1
                    if record_correct:
                        correct += 1
                    if record_partial_count > 0:
                        partial_correct += record_partial_hit / record_partial_count
                    if record_jaccard_count:
                        jaccard_sum += record_jaccard / record_jaccard_count
                continue

            else:  # level == 4
                record_correct = True
                has_valid = False
                record_jaccard = 0.0
                record_jaccard_count = 0
                record_partial_count = 0
                record_partial_hit = 0
                for true_l3_str in r["true_l3"]:
                    l3_parts = true_l3_str.split(" ", 1)
                    l3_code = l3_parts[0]
                    l3_name = l3_parts[1] if len(l3_parts) > 1 else l3_parts[0]
                    l2_name = name_by_l2_code.get(".".join(l3_code.split(".")[:2]) + ".0000.0000", l3_code)
                    prefix = f"{l2_name} → {l3_name} → "
                    candidates = r.get("candidates_l4", {}).get(l3_code, [])
                    if not candidates:
                        continue
                    has_valid = True
                    true_codes = {
                        s.split(" ")[0] for s in r["true_l4"]
                        if s.split(" ")[0].startswith(".".join(l3_code.split(".")[:3]))
                    }
                    n = len(true_codes)
                    scores = []
                    for c in candidates:
                        enc = tokenizer(
                            r["summary"], prefix + c["name"],
                            return_tensors="pt", truncation=True, max_length=MAX_LEN
                        ).to(device)
                        logits = model(**enc).logits
                        scores.append(logits[0, 0].item())
                    top_n = {candidates[i]["code"] for i in sorted(range(len(scores)), key=lambda x: -scores[x])[:n]}
                    if top_n != true_codes:
                        record_correct = False
                    record_partial_count += 1
                    if top_n & true_codes:
                        record_partial_hit += 1
                    if true_codes | top_n:
                        record_jaccard += len(top_n & true_codes) / len(top_n | true_codes)
                        record_jaccard_count += 1
                if has_valid:
                    total += 1
                    if record_correct:
                        correct += 1
                    if record_partial_count > 0:
                        partial_correct += record_partial_hit / record_partial_count
                    if record_jaccard_count:
                        jaccard_sum += record_jaccard / record_jaccard_count
                continue

    return {
        "exact": correct / total if total > 0 else 0.0,
        "jaccard": jaccard_sum / total if total > 0 else 0.0,
        "partial": partial_correct / total if total > 0 else 0.0,
    }

class NLIDataset(Dataset):
    def __init__(self, records, level: int, tokenizer, max_len: int, l2_candidates=None, n_neg=15, name_by_l2_code=None):
        self.samples = []
        self.tokenizer = tokenizer
        self.max_len = max_len

        for r in records:
            summary = r["summary"]
            if level == 2:
                candidates = l2_candidates
                true_codes_set = set()
                for true_str in r["true_l2"]:
                    parts = true_str.split(" ", 1)
                    code = parts[0]
                    name = parts[1] if len(parts) > 1 else (
                        next((c["name"] for c in candidates if c["code"] == code), None))
                    if not name:
                        continue
                    true_codes_set.add(code)
                    self.samples.append((summary, name, 0))
                negs = [c["name"] for c in candidates if c["code"] not in true_codes_set]
                negs_sample = random.sample(negs, min(n_neg, len(negs)))
                for neg in negs_sample:
                    self.samples.append((summary, neg, 1))

            elif level == 3:
                for true_l2_str in r["true_l2"]:
                    l2_parts = true_l2_str.split(" ", 1)
                    l2_code = l2_parts[0]
                    l2_name = l2_parts[1] if len(l2_parts) > 1 else l2_parts[0]
                    prefix = l2_name + " → "
                    candidates = r.get("candidates_l3", {}).get(l2_code, [])
                    if not candidates:
                        continue
                    true_codes_set = set()
                    for true_str in r["true_l3"]:
                        parts = true_str.split(" ", 1)
                        code = parts[0]
                        l2_prefix = ".".join(l2_code.split(".")[:2])
                        if not code.startswith(l2_prefix):
                            continue
                        name = parts[1] if len(parts) > 1 else next(
                            (c["name"] for c in candidates if c["code"] == code), None)
                        if not name:
                            continue
                        true_codes_set.add(code)
                        self.samples.append((summary, prefix + name, 0))
                    negs = [c["name"] for c in candidates if c["code"] not in true_codes_set]
                    negs_sample = random.sample(negs, min(n_neg, len(negs)))
                    for neg in negs_sample:
                        self.samples.append((summary, prefix + neg, 1))

            else:  # level == 4
                for true_l3_str in r["true_l3"]:
                    l3_parts = true_l3_str.split(" ", 1)
                    l3_code = l3_parts[0]
                    l3_name = l3_parts[1] if len(l3_parts) > 1 else l3_parts[0]
                    l2_code_from_l3 = ".".join(l3_code.split(".")[:2]) + ".0000.0000"
                    l2_name = name_by_l2_code.get(l2_code_from_l3, "")
                    prefix = f"{l2_name} → {l3_name} → "
                    candidates = r.get("candidates_l4", {}).get(l3_code, [])
                    if not candidates:
                        continue
                    true_codes_set = set()
                    for true_str in r["true_l4"]:
                        parts = true_str.split(" ", 1)
                        code = parts[0]
                        if not code.startswith(".".join(l3_code.split(".")[:3])):
                            continue
                        name = parts[1] if len(parts) > 1 else next(
                            (c["name"] for c in candidates if c["code"] == code), None)
                        if not name:
                            continue
                        true_codes_set.add(code)
                        self.samples.append((summary, prefix + name, 0))
                    negs = [c["name"] for c in candidates if c["code"] not in true_codes_set]
                    negs_sample = random.sample(negs, min(n_neg, len(negs)))
                    for neg in negs_sample:
                        self.samples.append((summary, prefix + neg, 1))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        premise, hypothesis, label = self.samples[idx]
        enc = self.tokenizer(
            premise, hypothesis,
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "label": torch.tensor(label, dtype=torch.long),
        }

def train(
    level: int,
    dataset_path: str = None,
    cats2_path: str = None,
    user2_path: str = None,
    output_dir: str = None,
    results_dir: str = None,
    epochs: int = None,
    batch_size: int = BATCH_SIZE,
):
    dataset_path = Path(dataset_path or DEFAULT_DATASET_PATH)
    cats2_path = Path(cats2_path or DEFAULT_CATS2_PATH)
    user2_path = Path(user2_path or DEFAULT_USER2_PATH)
    output_dir = Path(output_dir or DEFAULT_OUTPUT_DIR)
    results_dir = Path(results_dir or DEFAULT_RESULTS_DIR)

    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"L{level}"
    out_path.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print(f"Training KERYX-L{level}")
    print(f"  Dataset: {dataset_path}")
    print(f"  Base model: {user2_path}")
    print(f"  Output checkpoint: {out_path}")
    print("=" * 60)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    set_seed()
    cfg = LEVEL_CONFIG[level]
    EPOCHS = epochs if epochs is not None else cfg["epochs"]
    LR = cfg["lr"]

    with open(dataset_path, encoding="utf-8") as f:
        records = json.load(f)
    random.seed(42)
    random.shuffle(records)
    n = len(records)
    train_rec = records[:int(n * 0.9)]
    val_rec = records[int(n * 0.9):]

    with open(cats2_path, encoding="utf-8") as f:
        l2_candidates = json.load(f)["categories"]

    name_by_l2_code = {c["code"]: c["name"] for c in l2_candidates}
    tokenizer = AutoTokenizer.from_pretrained(str(user2_path))

    model = AutoModelForSequenceClassification.from_pretrained(
        str(user2_path), num_labels=2
    ).to("cuda")

    dataset = NLIDataset(train_rec, level, tokenizer, MAX_LEN, l2_candidates, n_neg=cfg["n_neg"], name_by_l2_code=name_by_l2_code)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    optimizer = AdamW(model.parameters(), lr=LR)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=len(dataloader) // 2,
        num_training_steps=len(dataloader) * EPOCHS,
    )

    model.train()

    best_val_cls_acc = 0.0
    history = []
    start_time = time.perf_counter()

    for epoch in range(EPOCHS):
        epoch_start = time.perf_counter()
        total_loss = 0
        correct = 0
        total = 0

        for batch in dataloader:
            input_ids = batch["input_ids"].to("cuda")
            attention_mask = batch["attention_mask"].to("cuda")
            labels = batch["label"].to("cuda")

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            total_loss += loss.item()
            preds = outputs.logits.argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total += len(labels)

        acc = correct / total * 100
        epoch_duration = time.perf_counter() - epoch_start
        epoch_loss = total_loss / len(dataloader)

        val_metrics = compute_cls_accuracy(val_rec, model, tokenizer, level, "cuda", name_by_l2_code, l2_candidates)
        print(f"  Epoch {epoch+1}/{EPOCHS} | loss={epoch_loss:.4f} | acc={acc:.1f}% | time={epoch_duration:.1f}s", flush=True)
        print(f"  Val: exact={val_metrics['exact']:.4f} jaccard={val_metrics['jaccard']:.4f} partial={val_metrics['partial']:.4f}", flush=True)

        val_score = val_metrics['jaccard'] if level == 4 else val_metrics['exact']
        is_best = val_score > best_val_cls_acc
        if is_best:
            best_val_cls_acc = val_score
            model.save_pretrained(str(out_path))
            tokenizer.save_pretrained(str(out_path))
            print(f"  [UPD] Best model saved (score={val_score:.4f})", flush=True)

        history.append({
            "epoch": epoch + 1,
            "loss": round(epoch_loss, 4),
            "acc": round(acc, 2),
            "duration_seconds": round(epoch_duration, 2),
            "val_metrics": {k: round(v, 4) for k, v in val_metrics.items()},
            "is_best": is_best,
        })

        model.train()

    total_duration = time.perf_counter() - start_time
    peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0

    print("=" * 60, flush=True)
    print(f"  [DONE] Level {level} completed in {total_duration:.2f}s ({total_duration/60:.2f}m)", flush=True)
    print(f"  Best Val Score: {best_val_cls_acc:.4f} | Peak VRAM: {peak_vram_mb:.1f} MB", flush=True)
    print("=" * 60, flush=True)

    metrics_result = {
        "level": level,
        "epochs": EPOCHS,
        "batch_size": batch_size,
        "max_len": MAX_LEN,
        "lr": LR,
        "n_neg": cfg["n_neg"],
        "total_duration_seconds": round(total_duration, 2),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "best_val_score": round(best_val_cls_acc, 4),
        "history": history,
    }

    metrics_file = results_dir / f"metrics_L{level}.json"
    with open(metrics_file, "w", encoding="utf-8") as f:
        json.dump(metrics_result, f, ensure_ascii=False, indent=2)

    return metrics_result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train KERYX hierarchical classifier (L2, L3, L4)")
    parser.add_argument("--level", type=int, choices=[2, 3, 4], required=True, help="Classification level (2, 3, or 4)")
    parser.add_argument("--output_dir", type=str, default=str(DEFAULT_OUTPUT_DIR), help="Output directory for checkpoints")
    parser.add_argument("--dataset_path", type=str, default=str(DEFAULT_DATASET_PATH), help="Path to training dataset JSON")
    parser.add_argument("--cats2_path", type=str, default=str(DEFAULT_CATS2_PATH), help="Path to cats2.json")
    parser.add_argument("--user2_path", type=str, default=str(DEFAULT_USER2_PATH), help="Path to base pretrained model")
    parser.add_argument("--results_dir", type=str, default=str(DEFAULT_RESULTS_DIR), help="Directory to save metrics JSON")
    parser.add_argument("--epochs", type=int, default=None, help="Override number of epochs")
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE, help="Training batch size")
    args = parser.parse_args()

    train(
        level=args.level,
        dataset_path=args.dataset_path,
        cats2_path=args.cats2_path,
        user2_path=args.user2_path,
        output_dir=args.output_dir,
        results_dir=args.results_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )
