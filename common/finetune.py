"""Shared encoder fine-tuning routine (used by bert_base/ and codebert_base/).

Protocol: fine-tune on train with class-weighted cross-entropy (the data is imbalanced:
RC ~40%, AT ~2%), pick the epoch with the best dev macro-F1 (early stopping), evaluate
that checkpoint on test. With ~230 training comments results vary a lot between runs, so
the whole procedure is repeated over several seeds and mean ± std is reported.

Context ablation (C1-C3, see common/context.py): the input becomes a sentence pair,
[CLS] comment [SEP] context [SEP] (token_type_ids mark the two parts for BERT). Truncation
is "longest_first", so the (usually much longer) context is cut before the comment.
Use --max-length 512 for the context settings.
"""
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from common.context import CONTEXT_SETTINGS, ENCODER_SETTINGS, add_context_arg
from common.data import ID2LABEL, LABEL2ID, LABELS, load_splits
from common.metrics import macro_f1, save_results, summarize_seeds


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class CommentDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length, contexts=None):
        if contexts is not None and any(contexts):
            self.enc = tokenizer(list(texts), list(contexts), truncation="longest_first",
                                 max_length=max_length)
        else:
            self.enc = tokenizer(list(texts), truncation=True, max_length=max_length)
        self.labels = [LABEL2ID[l] for l in labels]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}
        item["labels"] = self.labels[i]
        return item


def make_loader(ds, tokenizer, batch_size, shuffle, seed=0):
    def collate(batch):
        labels = torch.tensor([b.pop("labels") for b in batch])
        out = tokenizer.pad(batch, return_tensors="pt")
        out["labels"] = labels
        return out
    g = torch.Generator().manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, collate_fn=collate, generator=g)


def class_weights(labels, device) -> torch.Tensor:
    """Inverse-frequency weights (sklearn 'balanced'); unseen classes get weight 0."""
    counts = np.array([list(labels).count(l) for l in LABELS], dtype=float)
    w = np.where(counts > 0, counts.sum() / (len(LABELS) * np.maximum(counts, 1)), 0.0)
    return torch.tensor(w, dtype=torch.float, device=device)


@torch.no_grad()
def predict(model, loader, device) -> list[str]:
    model.eval()
    preds = []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items() if k != "labels"}
        logits = model(**batch).logits
        preds.extend(ID2LABEL[i] for i in logits.argmax(-1).tolist())
    return preds


def train_one_seed(model_name, splits, seed, args, device, out_dir: Path) -> dict:
    set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID).to(device)

    train, dev, test = splits["train"], splits["dev"], splits["test"]
    ds = {s: CommentDataset(df["text"], df["label"], tokenizer, args.max_length, df["context"])
          for s, df in splits.items()}
    train_loader = make_loader(ds["train"], tokenizer, args.batch_size, shuffle=True, seed=seed)
    dev_loader = make_loader(ds["dev"], tokenizer, args.eval_batch_size, shuffle=False)
    test_loader = make_loader(ds["test"], tokenizer, args.eval_batch_size, shuffle=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(args.warmup_ratio * total_steps), total_steps)
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights(train["label"], device) if args.class_weights else None)
    use_amp = device.type == "cuda" and args.fp16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_f1, best_state, best_epoch, bad_epochs, history = -1.0, None, 0, 0, []
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            labels = batch.pop("labels")
            with torch.autocast(device_type=device.type, enabled=use_amp):
                loss = loss_fn(model(**batch).logits.float(), labels)
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total_loss += loss.item()

        dev_f1 = macro_f1(dev["label"], predict(model, dev_loader, device))
        history.append({"epoch": epoch, "train_loss": total_loss / len(train_loader), "dev_macro_f1": dev_f1})
        print(f"  seed {seed} epoch {epoch:2d}: loss={history[-1]['train_loss']:.4f}  dev macro-F1={dev_f1:.3f}")
        if dev_f1 > best_f1:
            best_f1, best_epoch, bad_epochs = dev_f1, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"  early stop after epoch {epoch} (best epoch {best_epoch})")
                break

    model.load_state_dict(best_state)
    seed_dir = out_dir / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    (seed_dir / "history.json").write_text(json.dumps(history, indent=2))
    extra = {"model": model_name, "context": args.context, "seed": seed, "best_epoch": best_epoch, "dev_macro_f1": best_f1,
             "train_seconds": time.time() - t0, "hyperparameters": vars(args)}
    save_results(seed_dir / "dev", dev, predict(model, dev_loader, device), extra)
    metrics = save_results(seed_dir / "test", test, predict(model, test_loader, device), extra)
    if args.save_model:
        model.save_pretrained(seed_dir / "model")
        tokenizer.save_pretrained(seed_dir / "model")
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return metrics


def add_finetune_args(p):
    p.add_argument("--seeds", type=int, nargs="+", default=[13, 42, 87, 100, 2024])
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--patience", type=int, default=4, help="epochs without dev improvement before stopping")
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--eval-batch-size", type=int, default=64)
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-ratio", type=float, default=0.1)
    p.add_argument("--no-class-weights", dest="class_weights", action="store_false")
    p.add_argument("--no-fp16", dest="fp16", action="store_false")
    p.add_argument("--save-model", action="store_true", help="save the best checkpoint of each seed")
    add_context_arg(p, ENCODER_SETTINGS)   # C4 does not fit in 512 tokens
    return p


def run_finetune(model_name: str, args, out_dir: Path) -> dict:
    args.context = getattr(args, "context", None) or "C0"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[finetune] {model_name} on {device}; seeds={args.seeds}; context={args.context} "
          f"({CONTEXT_SETTINGS[args.context]}); max_length={args.max_length}")
    if args.context != "C0" and args.max_length < 512:
        print(f"[finetune] note: --max-length {args.max_length} leaves little room for context; 512 is recommended")
    splits = load_splits(context=args.context)
    per_seed = [train_one_seed(model_name, splits, s, args, device, Path(out_dir)) for s in args.seeds]
    return summarize_seeds(Path(out_dir) / "test", per_seed,
                           {"model": model_name, "context": args.context, "split": "test"})
