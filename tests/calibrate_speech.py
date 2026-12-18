"""Fit and evaluate speech temperature scaling: python -m tests.calibrate_speech."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from empath.dataset import dialogues
from empath.graphrag.tone import (
    NEGATIVE_LABELS, SPEECH_SUPPORTED, calibrate_speech, calibrate_text_only,
    derive_emotion_state)
from empath.recognition import LABELS, Recognizers, audio

EPSILON = 1e-12


def evaluate_audio(split, recognizer, temperature=None, limit=None):
    """Run real speech inference for a MELD split; optionally apply temperature."""
    rows = [row for group in dialogues(split).values() for row in group]
    rows = [row for row in rows if row.get("media")]
    if limit and limit < len(rows):
        rng = np.random.default_rng(42)
        indices = sorted(rng.choice(len(rows), size=limit, replace=False))
        rows = [rows[i] for i in indices]
    gold, raw, calibrated = [], [], []
    infer_ms = []
    for index, row in enumerate(rows, 1):
        wave = audio(row["media"])
        started = time.perf_counter()
        scores = recognizer.speech(wave)
        infer_ms.append((time.perf_counter() - started) * 1000)
        if scores is None:
            continue
        gold.append(LABELS.index(row["label"]))
        raw.append(scores)
        calibrated.append(
            calibrate_speech(scores, temperature=temperature,
                             supported=SPEECH_SUPPORTED)
            if temperature is not None else scores)
        if index % 500 == 0:
            print(f"  {split} {index}/{len(rows)}", flush=True)
    return dict(gold=gold, raw=raw, calibrated=calibrated,
                mean_inference_ms=float(np.mean(infer_ms)))


def nll(gold, distributions):
    return float(np.mean([
        -np.log(max(float(dist[target]), EPSILON))
        for target, dist in zip(gold, distributions)]))


def reliability(gold, distributions, bins=10):
    confidence = np.array([max(float(value) for value in dist) for dist in distributions])
    predictions = np.array([int(np.argmax(dist)) for dist in distributions])
    correct = predictions == np.array(gold)
    bucket = np.minimum((confidence * bins).astype(int), bins - 1)
    rows = []
    for i in range(bins):
        mask = bucket == i
        if not mask.any():
            continue
        rows.append(dict(low=i/bins, high=(i+1)/bins, count=int(mask.sum()),
                         accuracy=float(correct[mask].mean()), confidence=float(confidence[mask].mean())))
    return rows


def negative_metrics(gold, predictions):
    negative = {LABELS.index(name) for name in NEGATIVE_LABELS}
    y_true = [label in negative for label in gold]
    y_pred = [label in negative for label in predictions]
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0)
    return {
        "base_rate": float(np.mean(y_true)),
        "precision": float(precision), "recall": float(recall), "f1": float(f1),
        "accuracy": float(accuracy_score(y_true, y_pred)),
    }


def summarize(gold, distributions):
    if not gold:
        raise ValueError("No usable MELD audio; check split files and ffmpeg.")
    bins = reliability(gold, distributions)
    supported = [i for i, label in enumerate(gold) if LABELS[label] in SPEECH_SUPPORTED]
    predictions = [int(np.argmax(dist)) for dist in distributions]
    precision, recall, f1, support = precision_recall_fscore_support(
        gold, predictions, labels=range(len(LABELS)), zero_division=0)
    macro_p, macro_r, macro_f, _ = precision_recall_fscore_support(
        gold, predictions, labels=range(len(LABELS)), average="macro", zero_division=0)
    return {
        "count": len(gold),
        "accuracy": float(accuracy_score(gold, predictions)),
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f),
        "top2_accuracy": float(np.mean([LABELS[y] in SPEECH_SUPPORTED and
            y in sorted((LABELS.index(k) for k in SPEECH_SUPPORTED), key=p.__getitem__)[-2:]
            for y, p in zip(gold, distributions)])),
        "supported_count": len(supported),
        "supported_nll": nll([gold[i] for i in supported],
                             [distributions[i] for i in supported]) if supported else None,
        "reliability_bins": bins,
        "ece": sum(b["count"] * abs(b["accuracy"] - b["confidence"]) for b in bins)/len(gold),
        "mean_confidence": float(np.mean([
            max(float(value) for value in dist) for dist in distributions])),
        "negative": negative_metrics(gold, predictions),
        "per_class": {
            label: {
                "precision": float(precision[i]), "recall": float(recall[i]),
                "f1": float(f1[i]), "support": int(support[i])}
            for i, label in enumerate(LABELS)},
    }


def cached_subset(split):
    rows = [row for path in sorted(Path("data/features", split).glob("*.json"))
            for row in json.loads(path.read_text())["rows"]]
    return [(row["label"], row["features"]) for row in rows
            if row["features"].get("speech") and row["features"].get("text")]


def policy_metrics(rows, temperature, threshold):
    """Speech agreement policy on cached text+speech turns."""
    gold, text_negative, speech_negative, speech_positive, flagged = [], [], [], [], []
    for label, features in rows:
        gold.append(LABELS.index(label) in {LABELS.index(x) for x in NEGATIVE_LABELS})
        text_state = derive_emotion_state(
            "", row={"features": {"text": calibrate_text_only(features["text"])}})
        text_neg = text_state["label"] in ("frustration", "anxiety", "sadness")
        speech = calibrate_speech(features["speech"], temperature=temperature,
                                  supported=SPEECH_SUPPORTED)
        speech_label = LABELS[int(np.argmax(speech))]
        speech_conf = max(float(value) for value in speech)
        speech_neg = speech_label in ("anger", "sadness")
        speech_pos = speech_label == "joy"
        text_negative.append(text_neg)
        speech_negative.append(speech_neg)
        speech_positive.append(speech_pos)
        flagged.append(bool(text_neg and speech_neg and speech_conf >= threshold))
    negative = list(map(bool, gold))

    def prf(prediction):
        tp = sum(a and b for a, b in zip(negative, prediction))
        fp = sum((not a) and b for a, b in zip(negative, prediction))
        fn = sum(a and (not b) for a, b in zip(negative, prediction))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return {"flagged": int(sum(prediction)), "precision": precision,
                "recall": recall, "f1": f1}

    return {
        "count": len(rows),
        "text_negative": prf(text_negative),
        "speech_negative": prf(speech_negative),
        "agreement": prf(flagged),
        "speech_positive_when_text_negative": int(sum(
            t and p for t, p in zip(text_negative, speech_positive))),
    }


def choose_threshold(gold, raw, temperature):
    """Select a calibrated confidence floor for negative speech cues on dev."""
    negative = {LABELS.index(name) for name in ("anger", "sadness")}
    scaled = [calibrate_speech(dist, temperature=temperature,
                               supported=SPEECH_SUPPORTED) for dist in raw]
    truth = [label in negative for label in gold]
    table = []
    for threshold in (0.30, 0.35, 0.40, 0.45, 0.50, 0.55):
        flagged = [
            (int(np.argmax(dist)) in negative) and max(float(v) for v in dist) >= threshold
            for dist in scaled]
        tp = sum(a and b for a, b in zip(truth, flagged))
        fp = sum((not a) and b for a, b in zip(truth, flagged))
        fn = sum(a and (not b) for a, b in zip(truth, flagged))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        table.append({
            "threshold": threshold, "flagged": int(sum(flagged)),
            "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        })
    minimum = max(10, int(0.05 * len(gold)))
    eligible = [row for row in table if row["flagged"] >= minimum]
    if not eligible:
        eligible = [row for row in table if row["flagged"] > 0] or table
    choice = max(eligible, key=lambda row: (
        row["precision"], row["recall"], row["threshold"]))
    return choice, table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit-dev", type=int, help="Sample size for calibration fit.")
    parser.add_argument("--limit-test", type=int, help="Sample size for test evaluation.")
    parser.add_argument("--skip-test", action="store_true")
    parser.add_argument("--output", type=Path,
                        default=Path("models/research/speech_calibration.json"))
    args = parser.parse_args()
    if (args.limit_dev is not None or args.limit_test is not None or args.skip_test) and \
            args.output.resolve() == Path("models/research/speech_calibration.json").resolve():
        parser.error("Use a separate --output for partial runs to preserve the full calibration.")
    recognizer = Recognizers()
    print("Running SpeechBrain on MELD dev audio...", flush=True)
    dev = evaluate_audio("dev", recognizer, limit=args.limit_dev)
    print(f"  dev usable clips: {len(dev['gold'])}", flush=True)

    fit = [(y, p) for y, p in zip(dev["gold"], dev["raw"]) if LABELS[y] in SPEECH_SUPPORTED]
    if not fit:
        parser.error("No supported dev clips found")

    def objective(temperature):
        scaled = [calibrate_speech(dist, temperature=temperature,
                                   supported=SPEECH_SUPPORTED)
                  for _, dist in fit]
        return nll([y for y, _ in fit], scaled)

    fitted = minimize_scalar(objective, bounds=(0.05, 50.0), method="bounded")
    temperature = float(fitted.x)
    print(f"fitted temperature: {temperature:.3f}", flush=True)

    cached_dev = cached_subset("dev")
    cached_test = cached_subset("test")
    choice, threshold_table = choose_threshold(dev["gold"], dev["raw"], temperature)
    threshold = float(choice["threshold"])
    conflict_threshold = max(0.50, threshold)
    print(f"selected speech threshold: {threshold:.2f} (dev precision {choice['precision']:.2f})", flush=True)

    calibrated_dev = [calibrate_speech(dist, temperature=temperature,
                                       supported=SPEECH_SUPPORTED)
                      for dist in dev["raw"]]
    report = {
        "model": "speechbrain/emotion-recognition-wav2vec2-IEMOCAP",
        "supported_labels": list(SPEECH_SUPPORTED),
        "temperature": temperature,
        "threshold": threshold,
        "conflict_threshold": conflict_threshold,
        "fit_split": "MELD dev",
        "calibration": {
            "dev_raw": summarize(dev["gold"], dev["raw"]),
            "dev_calibrated": summarize(dev["gold"], calibrated_dev),
            "dev_mean_inference_ms": dev["mean_inference_ms"],
        },
        "threshold_selection": {
            "source": "full MELD dev speech predictions (negative anger/sadness)",
            "chosen": threshold,
            "table": threshold_table,
        },
        "policy": {
            "cached_dev": policy_metrics(cached_dev, temperature, threshold),
            "cached_test": policy_metrics(cached_test, temperature, threshold),
        },
    }
    if not args.skip_test:
        print("Running SpeechBrain on MELD test audio...", flush=True)
        test = evaluate_audio("test", recognizer, limit=args.limit_test)
        calibrated_test = [calibrate_speech(dist, temperature=temperature,
                                            supported=SPEECH_SUPPORTED)
                           for dist in test["raw"]]
        report["test"] = {
            "raw": summarize(test["gold"], test["raw"]),
            "calibrated": summarize(test["gold"], calibrated_test),
            "mean_inference_ms": test["mean_inference_ms"],
            "argmax_unchanged": bool(all(
                int(np.argmax(raw)) == int(np.argmax(cal))
                for raw, cal in zip(test["raw"], calibrated_test))),
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(args.output)
    print(f"wrote {args.output}")
    print("dev raw:", {k: round(report["calibration"]["dev_raw"][k], 3)
                       for k in ("accuracy", "macro_f1", "supported_nll", "ece")})
    print("dev calibrated:", {k: round(report["calibration"]["dev_calibrated"][k], 3)
                              for k in ("accuracy", "macro_f1", "supported_nll", "ece")})
    if "test" in report:
        for name in ("raw", "calibrated"):
            row = report["test"][name]
            print(f"test {name}:", {k: round(row[k], 3)
                                    for k in ("accuracy", "macro_f1", "supported_nll", "ece")})
        print("test negative:", {k: round(v, 3) for k, v in
                                 report["test"]["calibrated"]["negative"].items()})
    print("policy cached dev:", report["policy"]["cached_dev"]["agreement"])
    print("policy cached test:", report["policy"]["cached_test"]["agreement"])
