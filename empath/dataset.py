"""Extract aligned MELD features: python -m empath.dataset [--dialogues N]."""
import argparse
import csv
import json
import os
from collections import defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile

from .recognition import Recognizers, TEXT

MELD = Path("data/MELD.Raw")
SPLITS = {"train": ("train/train_sent_emo.csv", "train/train_splits"),
          "dev": ("dev_sent_emo.csv", "dev_splits_complete"),
          "test": ("test_sent_emo.csv", "output_repeated_splits_test")}


def dialogues(split, root=MELD):
    annotation, media = SPLITS[split]
    groups = defaultdict(list)
    with (root/annotation).open(encoding="utf-8-sig", errors="replace") as f:
        for row in csv.DictReader(f):
            d, u = int(row["Dialogue_ID"]), int(row["Utterance_ID"])
            path = root/media/f"dia{d}_utt{u}.mp4"
            groups[d].append(dict(id=u, speaker=row["Speaker"], text=row["Utterance"],
                                  label=row["Emotion"], media=str(path) if path.is_file() else None))
    return {d: sorted(rows, key=lambda r: r["id"]) for d, rows in groups.items()}


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        json.dump(data, f, ensure_ascii=False)
    os.replace(f.name, path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dialogues", type=int, help="Maximum complete dialogues per split")
    p.add_argument("--root", type=Path, default=MELD)
    p.add_argument("--output", type=Path, default=Path("data/features"))
    p.add_argument("--text-model", default=TEXT)
    args = p.parse_args()
    recognizers = Recognizers(args.text_model)
    for split in SPLITS:
        for d, rows in list(dialogues(split, args.root).items())[:args.dialogues]:
            dest = args.output/split/f"{d}.json"
            if dest.exists():
                if json.loads(dest.read_text())["text_model"] != args.text_model:
                    raise ValueError("Use a separate feature directory for each text model.")
                continue
            for row in rows:
                row["features"] = recognizers.extract(row["text"], row["media"])
            write_json(dest, dict(text_model=args.text_model, rows=rows))
            print(split, d, len(rows), flush=True)


if __name__ == "__main__":
    main()
