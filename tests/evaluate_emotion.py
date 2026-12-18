"""Emotion model benchmark: python -m tests.evaluate_emotion [--limit N]."""
import argparse
import json
from pathlib import Path
from statistics import mean
import time

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from empath.dataset import dialogues
from empath.recognition import LABELS, Recognizers, audio

NEGATIVE = {"anger", "disgust", "fear", "sadness"}


def summarize(y, pred, scores=None):
    """Per-class and macro metrics; y and pred are label indices."""
    p, r, f, support = precision_recall_fscore_support(
        y, pred, labels=range(len(LABELS)), zero_division=0)
    macro_p, macro_r, macro_f, _ = precision_recall_fscore_support(
        y, pred, labels=range(len(LABELS)), average="macro", zero_division=0)
    result = {
        "count": len(y),
        "accuracy": accuracy_score(y, pred),
        "macro_precision": macro_p,
        "macro_recall": macro_r,
        "macro_f1": macro_f,
        "per_class": {
            label: {"precision": float(p[i]), "recall": float(r[i]),
                    "f1": float(f[i]), "support": int(support[i])}
            for i, label in enumerate(LABELS)},
        "predicted": {label: int(sum(1 for value in pred if value == i))
                      for i, label in enumerate(LABELS)},
        "confusion": confusion_matrix(y, pred, labels=range(len(LABELS))).tolist(),
    }
    if scores is not None:
        result["top2_accuracy"] = float(mean(
            1.0 if gold in np.argsort(score)[-2:] else 0.0
            for gold, score in zip(y, scores)))
        result["mean_confidence"] = float(mean(float(max(score)) for score in scores))
    negative_gold = [LABELS[i] in NEGATIVE for i in y]
    negative_pred = [LABELS[i] in NEGATIVE for i in pred]
    bp, br, bf, _ = precision_recall_fscore_support(
        negative_gold, negative_pred, average="binary", zero_division=0)
    result["negative_binary"] = {
        "base_rate": float(sum(negative_gold) / len(negative_gold)) if negative_gold else 0.0,
        "precision": float(bp), "recall": float(br), "f1": float(bf),
        "accuracy": float(accuracy_score(negative_gold, negative_pred)) if negative_gold else 0.0,
    }
    return result


def full_speech_test(limit=None, seed=42):
    """Run real SpeechBrain inference on MELD test audio."""
    rows = [row for group in dialogues("test").values() for row in group]
    rows = [row for row in rows if row.get("media")]
    if limit and limit < len(rows):
        # Stratified by gold label so rare classes remain represented.
        rng = np.random.default_rng(seed)
        by_label = {}
        for row in rows:
            by_label.setdefault(row["label"], []).append(row)
        chosen = []
        labels = sorted(by_label, key=lambda name: len(by_label[name]))
        for i, label in enumerate(labels):
            group = by_label[label]
            take = limit // len(labels) + (1 if i < limit % len(labels) else 0)
            indices = rng.choice(len(group), size=min(take, len(group)), replace=False)
            chosen.extend(group[j] for j in sorted(indices))
        rows = sorted(chosen, key=lambda row: (row["media"], row["id"]))
    recognizer = Recognizers()
    started = time.perf_counter()
    recognizer.voice
    load_seconds = time.perf_counter() - started
    y, pred, scores, extract_ms, infer_ms = [], [], [], [], []
    skipped = 0
    for index, row in enumerate(rows, 1):
        t = time.perf_counter()
        wave = audio(row["media"])
        extract_ms.append((time.perf_counter() - t) * 1000)
        t = time.perf_counter()
        values = recognizer.speech(wave)
        infer_ms.append((time.perf_counter() - t) * 1000)
        if values is None:
            skipped += 1
            continue
        y.append(LABELS.index(row["label"]))
        pred.append(int(np.argmax(values)))
        scores.append(values)
        if index % 250 == 0:
            print(f"  speech {index}/{len(rows)}", flush=True)
    result = summarize(y, pred, scores)
    result.update(
        split="MELD test", dialogues=len(dialogues("test")),
        runs=len(rows), skipped=skipped, media_present=len(rows),
        model="speechbrain/emotion-recognition-wav2vec2-IEMOCAP",
        model_load_s=load_seconds,
        mean_extract_ms=float(mean(extract_ms)),
        mean_inference_ms=float(mean(infer_ms)),
        p95_inference_ms=float(np.percentile(infer_ms, 95)),
    )
    return result


def cached_modalities():
    """Metrics for the 16-dialogue precomputed feature subset."""
    rows = [row for path in sorted(Path("data/features/test").glob("*.json"))
            for row in json.loads(path.read_text())["rows"]]
    gold = [LABELS.index(row["label"]) for row in rows]
    result = {}
    for mode in ("text", "speech", "face"):
        selected = [(index, row) for index, row in enumerate(rows)
                    if row["features"].get(mode)]
        y = [gold[index] for index, _ in selected]
        predictions = [
            int(np.argmax(row["features"][mode])) for _, row in selected]
        result[mode] = summarize(y, predictions,
                                 [row["features"][mode] for _, row in selected])
    all_present = [index for index, row in enumerate(rows)
                   if all(row["features"].get(mode) for mode in ("text", "speech", "face"))]
    y = [gold[index] for index in all_present]
    result["matched_subset"] = {
        mode: summarize(y, [int(np.argmax(rows[index]["features"][mode]))
                            for index in all_present])
        for mode in ("text", "speech", "face")}
    for name in ("fusion", "gnn"):
        path = Path("models/research/metrics.json")
        if path.exists():
            report = json.loads(path.read_text())
            result[name] = report.get("models", {}).get(name)
            result.setdefault("matched_subset", {})[name] = (
                report.get("matched_subset", {}).get(name))
    return result


def demo_audio():
    """Classify the bundled demo recordings with the speech model."""
    recognizer = Recognizers()
    outputs = {}
    for path in sorted(Path("data/audio").glob("*.wav")):
        wave = audio(path)
        outputs[path.name] = {
            "seconds": round(wave.numel() / 16000, 2),
            "scores": dict(zip(LABELS, map(float, recognizer.speech(wave) or []))),
        }
    return outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, help="Stratified sample size for fresh speech inference.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("reports/emotion_eval.json"))
    args = parser.parse_args()
    speech = full_speech_test(args.limit, args.seed)
    report = {
        "labels": list(LABELS),
        "full_test_speech": speech,
        "cached_subset": cached_modalities(),
        "demo_audio": demo_audio(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print("full test speech:", {key: round(speech[key], 3) for key in
                                ("count", "accuracy", "macro_f1", "top2_accuracy")})
    print("negative binary:", {key: round(speech["negative_binary"][key], 3)
                               for key in ("precision", "recall", "f1", "base_rate")})
    for mode, row in report["cached_subset"].items():
        if mode == "matched_subset":
            continue
        if row and "accuracy" in row:
            print(f"cached {mode}: n={row['count']} acc={row['accuracy']:.3f} macro_f1={row['macro_f1']:.3f}")
    print("demo audio:", {name: max(data["scores"], key=data["scores"].get)
                          if data["scores"] else None
                          for name, data in report["demo_audio"].items()})
