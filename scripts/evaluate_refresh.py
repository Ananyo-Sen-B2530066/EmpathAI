"""Evaluate the MELD text refresh and retrain on aligned cached pilot features."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import torch

from empath.dataset import dialogues, write_json
from empath.recognition import LABELS, TEXT, Recognizers
from empath.train import metrics

@torch.inference_mode()
def predict(checkpoint, features):
    encoder = Recognizers(checkpoint)
    tokenizer, model = encoder.language
    order = [model.config.label2id[label] for label in LABELS]
    result = {}
    for split in ("train", "dev", "test"):
        groups = dialogues(split)
        rows = [r for group in groups.values() for r in group]
        if split == "train" and checkpoint == TEXT:
            continue
        for start in range(0, len(rows), 32):
            batch = rows[start:start+32]
            tokens = tokenizer([r["text"] for r in batch], truncation=True, max_length=256,
                               padding=True, return_tensors="pt").to(encoder.device)
            scores = model(**tokens).logits[:, order].softmax(-1).tolist()
            for row, vector in zip(batch, scores, strict=True):
                row["scores"] = vector
        if split != "train":
            result[split] = metrics([LABELS.index(r["label"]) for r in rows],
                                    [r["scores"].index(max(r["scores"])) for r in rows])
            print(checkpoint, split, result[split]["macro_f1"], flush=True)
        if checkpoint == TEXT:
            continue
        for path in sorted((Path("data/features")/split).glob("*.json")):
            doc = json.loads(path.read_text())
            if doc["text_model"] != TEXT:
                raise ValueError(f"Unexpected baseline in {path}")
            for old, new in zip(doc["rows"], groups[int(path.stem)], strict=True):
                if any(old[k] != new[k] for k in ("id", "speaker", "text", "label")):
                    raise ValueError(f"Misaligned pilot features in {path}")
                old["features"]["text"] = new["scores"]
            doc["text_model"] = checkpoint
            write_json(features/split/path.name, doc)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", choices=["refresh", "balanced"], default="refresh")
    run = parser.parse_args().run
    root = Path(f"models/meld_{run}")
    features = Path(f"data/meld_{run}")
    trials = json.loads((root/"text/trials.json").read_text())
    result = {"labels": LABELS, "text_trials": trials, "baseline": predict(TEXT, features),
              "tuned": predict(str(root/"text"), features)}
    if abs(result["tuned"]["dev"]["macro_f1"] - max(t["dev_macro_f1"] for t in trials)) > 1e-6:
        raise ValueError("Reloaded checkpoint did not reproduce best validation macro-F1")
    for name, inputs, output in (("control", "data/features", root/"control"),
                                 ("pilot", features, root)):
        subprocess.run([sys.executable, "-m", "empath.train", "--features", str(inputs),
                        "--output", str(output), "--balance", "--epochs", "80",
                        "--patience", "15", "--lr", "0.005", "0.01", "--seed", "42"], check=True)
        result[name] = json.loads((output/"metrics.json").read_text())
    original = json.loads(Path("models/research/metrics.json").read_text())
    result["original_matched"] = original["matched_subset"]
    for mode in ("speech", "face"):
        if original["matched_subset"][mode] != result["pilot"]["matched_subset"][mode]:
            raise ValueError("Pilot coverage changed")
    write_json(Path(f"docs/meld-{run}.json"), result)


if __name__ == "__main__":
    main()
