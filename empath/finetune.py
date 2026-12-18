"""Compare a frozen text backbone with updating its final transformer layer."""
import argparse
from itertools import chain
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .dataset import dialogues, write_json
from .recognition import LABELS, TEXT, Recognizers
from .train import metrics


def run(args):
    sets = {}
    for split in ("train", "dev"):
        sets[split] = list(chain.from_iterable(list(dialogues(split).values())[:args.dialogues]))
    best, trials = -1, []
    for layers in args.layers:
        for lr in args.lr:
            torch.manual_seed(42)
            recognizers = Recognizers(args.base)
            tok, model = recognizers.language
            weights = None
            if args.balance:
                ids = [model.config.label2id[r["label"]] for r in sets["train"]]
                counts = torch.bincount(torch.tensor(ids), minlength=len(LABELS))
                weights = counts.clamp_min(1).float().rsqrt().to(recognizers.device)
            model.set_attn_implementation("eager")
            model.base_model.requires_grad_(False)
            blocks = model.base_model.encoder.layer
            if not 0 <= layers <= len(blocks):
                raise ValueError(f"layers must be between zero and {len(blocks)}")
            for block in blocks[len(blocks)-layers:]:
                block.requires_grad_(True)
            for module in model.classifier.modules():
                if isinstance(module, torch.nn.Dropout):
                    module.p = args.dropout
            model.config.classifier_dropout = args.dropout
            optimizer = getattr(torch.optim, args.optimizer)(
                (p for p in model.parameters() if p.requires_grad), lr=lr, weight_decay=args.weight_decay)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=1)
            trial_best, stale = -1, 0
            for epoch in range(args.epochs):
                for split in ("train", "dev"):
                    training = split == "train"
                    model.train(training)
                    truth, pred = [], []
                    for batch in DataLoader(sets[split], batch_size=args.batch_size, shuffle=training,
                                            collate_fn=list):
                        x = tok([r["text"] for r in batch], truncation=True, max_length=256,
                                padding=True, return_tensors="pt").to(recognizers.device)
                        y = torch.tensor([model.config.label2id[r["label"]] for r in batch], device=recognizers.device)
                        with torch.set_grad_enabled(training):
                            logits = model(**x).logits
                            if training:
                                optimizer.zero_grad()
                                torch.nn.functional.cross_entropy(logits, y, weight=weights).backward()
                                optimizer.step()
                        truth.extend(y.tolist())
                        pred.extend(logits.argmax(-1).tolist())
                score = metrics(truth, pred)["macro_f1"]
                trials.append(dict(layers=layers, lr=lr, epoch=epoch+1, dev_macro_f1=score))
                print(trials[-1], flush=True)
                scheduler.step(score)
                if score > best:
                    best = score
                    model.save_pretrained(args.output)
                    tok.save_pretrained(args.output)
                if score > trial_best:
                    trial_best, stale = score, 0
                else:
                    stale += 1
                if stale >= args.patience:
                    break
    write_json(args.output/"trials.json", trials)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("models/tuned_text"))
    p.add_argument("--base", default=TEXT, help="Initial pretrained model or local checkpoint")
    p.add_argument("--balance", action="store_true", help="Use inverse square root training frequencies")
    p.add_argument("--dialogues", type=int)
    p.add_argument("--layers", type=int, nargs="+", default=[0, 1])
    p.add_argument("--lr", type=float, nargs="+", default=[1e-5, 5e-5])
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--optimizer", choices=["AdamW", "Adam", "SGD"], default="AdamW")
    p.add_argument("--weight-decay", type=float, default=.01)
    p.add_argument("--dropout", type=float, default=.1)
    p.add_argument("--patience", type=int, default=2)
    args = p.parse_args()
    if Path(args.base).resolve() == args.output.resolve():
        p.error("Choose a different output directory to preserve the base model.")
    run(args)
