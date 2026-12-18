"""Train dialogue-level ablations with development-set model selection."""
import argparse
import json
from copy import deepcopy
from pathlib import Path

import torch
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from torch_geometric.loader import DataLoader

from .dataset import write_json
from .graph import EmotionNet, conversation
from .recognition import LABELS, MODES


def metrics(y, pred):
    labels = list(range(len(LABELS)))
    if not y:
        return {"count": 0}
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=labels, average="macro", zero_division=0)
    return dict(count=len(y), accuracy=accuracy_score(y, pred), macro_precision=p,
                macro_recall=r, macro_f1=f, confusion=confusion_matrix(y, pred, labels=labels).tolist())


@torch.no_grad()
def evaluate(model, batches):
    model.eval()
    y, pred = [], []
    for batch in batches:
        y.extend(batch.y.tolist())
        pred.extend(model(batch).argmax(-1).tolist())
    return metrics(y, pred)


def train(args):
    rows = {}
    datasets = {}
    encoders = set()
    for split in ("train", "dev", "test"):
        rows[split], datasets[split] = [], []
        for path in sorted((args.features/split).glob("*.json")):
            doc = json.loads(path.read_text())
            encoders.add(doc["text_model"])
            turns = doc["rows"]
            _, data = conversation(turns)
            data.y = torch.tensor([LABELS.index(row["label"]) for row in turns])
            datasets[split].append(data)
            rows[split].extend(turns)
        if not rows[split]:
            raise ValueError(f"Missing {split} features. Run python -m empath.dataset first.")
    if len(encoders) != 1:
        raise ValueError("Feature sets must use the same text checkpoint.")
    args.output.mkdir(parents=True, exist_ok=True)
    weights = None
    if args.balance:
        counts = torch.bincount(torch.cat([d.y for d in datasets["train"]]), minlength=len(LABELS))
        weights = counts.clamp_min(1).float().reciprocal()
    test = rows["test"]
    report = {"labels": LABELS, "split_counts": {k: len(v) for k, v in rows.items()}, "models": {}}
    if args.balance:
        report["inverse_frequency_train_counts"] = counts.tolist()
    for mode in MODES:
        present = [row for row in test if row["features"][mode] is not None]
        report["models"][mode] = metrics([LABELS.index(row["label"]) for row in present],
                                         [torch.tensor(row["features"][mode]).argmax().item() for row in present])
    all_present = torch.tensor([all(row["features"][m] is not None for m in MODES) for row in test])
    report["matched_subset"] = {}
    for mode in MODES:
        selected = [r for r, keep in zip(test, all_present) if keep]
        report["matched_subset"][mode] = metrics([LABELS.index(r["label"]) for r in selected],
                                                  [torch.tensor(r["features"][mode]).argmax().item() for r in selected])
    for name in ("fusion", "gnn"):
        best = -1
        trials = []
        profiles = [(args.hidden, args.dropout, args.batch_size, args.optimizer, args.weight_decay, args.epochs, args.patience)]
        if args.sweep:
            profiles.extend([(16, .1, 4, "Adam", .001, 30, 4), (64, .3, 16, "AdamW", .03, 50, 8)])
        for lr, profile in ((lr, p) for p in profiles for lr in args.lr):
            hidden, dropout, batch_size, opt, decay, epochs, patience = profile
            config = dict(lr=lr, hidden=hidden, dropout=dropout, batch_size=batch_size, optimizer=opt,
                          weight_decay=decay, epoch_limit=epochs, patience=patience)
            torch.manual_seed(args.seed)
            model = EmotionNet(name == "gnn", dropout, hidden)
            optimizer = getattr(torch.optim, opt)(model.parameters(), lr=lr, weight_decay=decay)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=2)
            loader = DataLoader(datasets["train"], batch_size=batch_size, shuffle=True)
            trial_best, stale = -1, 0
            for epoch in range(epochs):
                model.train()
                for batch in loader:
                    optimizer.zero_grad()
                    torch.nn.functional.cross_entropy(model(batch), batch.y, weight=weights).backward()
                    optimizer.step()
                f = evaluate(model, datasets["dev"])["macro_f1"]
                scheduler.step(f)
                if f > best:
                    best, state = f, deepcopy(model.state_dict())
                    choice = dict(**config, epoch=epoch+1, dev_macro_f1=f)
                if f > trial_best:
                    trial_best, stale = f, 0
                else:
                    stale += 1
                if stale >= patience:
                    break
            trials.append(dict(**config, epochs_run=epoch+1, best_dev_macro_f1=trial_best))
        model = EmotionNet(name == "gnn", choice["dropout"], choice["hidden"])
        model.load_state_dict(state)
        report.setdefault("validation_trials", {})[name] = trials
        report["models"][name] = {**evaluate(model, datasets["test"]), **choice}
        with torch.no_grad():
            preds = torch.cat([model(d).argmax(-1) for d in datasets["test"]])
        gold = torch.cat([d.y for d in datasets["test"]])
        report["matched_subset"][name] = metrics(gold[all_present].tolist(), preds[all_present].tolist())
        torch.save(dict(weights=state, text_model=next(iter(encoders)), labels=LABELS,
                        hidden=choice["hidden"]), args.output/f"{name}.pt")
    write_json(args.output/"metrics.json", report)
    print({k: v.get("macro_f1") for k, v in report["models"].items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--features", type=Path, default=Path("data/features"))
    p.add_argument("--hidden", type=int, default=32)
    p.add_argument("--sweep", action="store_true", help="Compare three training profiles across the requested learning rates.")
    p.add_argument("--balance", action="store_true", help="Weight classes by inverse training frequency.")
    p.add_argument("--output", type=Path, default=Path("models/research"))
    p.add_argument("--lr", type=float, nargs="+", default=[.001, .005])
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--optimizer", choices=["AdamW", "Adam", "SGD"], default="AdamW")
    p.add_argument("--weight-decay", type=float, default=.01)
    p.add_argument("--dropout", type=float, default=.2)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if (args.sweep or args.balance) and args.output.resolve() == Path("models/research").resolve():
        p.error("Use a separate --output directory to preserve the original pilot.")
    train(args)
