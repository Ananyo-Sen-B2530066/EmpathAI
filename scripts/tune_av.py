"""Fine-tune pretrained emotion heads and rebuild the matched MELD pilot."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

import torch
from scipy.optimize import minimize_scalar
from safetensors.torch import save_file

from empath.dataset import dialogues, write_json
from empath.graphrag.tone import SPEECH_SUPPORTED, calibrate_speech
from empath.recognition import (ALIASES, FACE_REVISION, LABELS, SPEECH_REVISION,
                                Recognizers, UI_MODELS, aligned)
from empath.train import metrics
from scripts.cache_av import CACHE
from tests.calibrate_speech import choose_threshold, nll, summarize

OUTPUT = Path("models/meld_av_candidate")
FEATURES = Path("data/meld_av")


def subset(split, start, stop):
    groups = {}
    for d, originals in list(dialogues(split).items())[start:stop]:
        rows = torch.load(CACHE/split/f"{d}.pt", weights_only=True, map_location="cpu")
        for row, original in zip(rows, originals, strict=True):
            if any(row[k] != v for k, v in original.items()):
                raise ValueError(f"Stale embedding cache: {split}/{d}")
        groups[d] = rows
    return groups


def flatten(groups):
    return [r for rows in groups.values() for r in rows]


def train_head(mode, head, names, train, dev):
    # Each clip contributes one loss regardless of the number of sampled faces.
    rows = [r for r in train if r[mode] is not None and r["label"] in names]
    y = torch.tensor([names.index(r["label"]) for r in rows])
    counts = y.bincount(minlength=len(names))
    if not counts.all():
        raise ValueError(f"Missing training labels for {mode}: {counts}")
    validation = [r for r in dev if r[mode] is not None]
    gold = [LABELS.index(r["label"]) for r in validation]

    @torch.no_grad()
    def evaluate(layer):
        pred = [layer(r[mode]).softmax(-1).mean(0).argmax().item() for r in validation]
        return metrics(gold, [LABELS.index(names[i]) for i in pred])["macro_f1"]

    report = dict(names=names, counts=counts.tolist(), train=len(rows), dev=len(gold),
                  baseline_dev_macro_f1=evaluate(head), trials=[])
    best = -1
    for lr in (0.001, 0.005, 0.02):
        torch.manual_seed(42)
        layer = deepcopy(head).requires_grad_(True)
        opt = torch.optim.AdamW(layer.parameters(), lr=lr)
        scores = []
        for epoch in range(20):
            for batch in torch.randperm(len(rows)).split(32):
                clips = [rows[i][mode] for i in batch.tolist()]
                probs = layer(torch.cat(clips)).softmax(-1)
                pooled = torch.stack([x.mean(0) for x in probs.split([len(x) for x in clips])])
                loss = torch.nn.functional.nll_loss(pooled.clamp_min(1e-30).log(), y[batch],
                                                    weight=counts.float().rsqrt())
                opt.zero_grad()
                loss.backward()
                opt.step()
            score = evaluate(layer)
            scores.append(score)
            if score > best:
                best, winner = score, deepcopy(layer).eval().requires_grad_(False)
                report.update(lr=lr, epoch=epoch+1, dev_macro_f1=score)
        report["trials"].append(dict(lr=lr, dev_macro_f1=scores))
    print(mode, len(rows), report["baseline_dev_macro_f1"], best, flush=True)
    return winner, report


def calibrate(dev, test):
    gold = [LABELS.index(r["label"]) for r in dev if r["features"]["speech"]]
    raw = [r["features"]["speech"] for r in dev if r["features"]["speech"]]
    fit = [i for i, y in enumerate(gold) if LABELS[y] in SPEECH_SUPPORTED]

    def scale(p, t):
        return calibrate_speech(p, temperature=t, supported=SPEECH_SUPPORTED)

    def objective(t):
        return nll([gold[i] for i in fit], [scale(raw[i], t) for i in fit])

    temp = float(minimize_scalar(objective, bounds=(0.05, 50), method="bounded").x)
    choice, table = choose_threshold(gold, raw, temp)
    # Preserve the previous policy floor even if a smaller threshold wins.
    threshold = max(0.55, choice["threshold"])
    present = [r for r in test if r["features"]["speech"]]
    truth = [LABELS.index(r["label"]) for r in present]
    scores = [r["features"]["speech"] for r in present]
    return dict(temperature=temp, supported_labels=SPEECH_SUPPORTED, threshold=threshold,
                conflict_threshold=threshold, fit_count=len(fit), dev_count=len(gold),
                threshold_trials=table, test=dict(raw=summarize(truth, scores),
                calibrated=summarize(truth, [scale(p, temp) for p in scores])))


def main():
    torch.set_num_threads(1)
    train, dev = flatten(subset("train", 16, 80)), flatten(subset("dev", 16, 32))
    text = (UI_MODELS/"text.safetensors").as_posix()
    rec = Recognizers(text)
    face, voice = rec.vision[1], rec.voice
    layers = {"face": face.classifier, "speech": voice.mods.output_mlp.w}
    labels = {"face": face.config.id2label, "speech": voice.hparams.label_encoder.ind2lab}
    report = dict(face_revision=FACE_REVISION, speech_revision=SPEECH_REVISION,
                  train_turns=len(train), dev_turns=len(dev))
    OUTPUT.mkdir(exist_ok=True)
    original = {}
    for mode, layer in layers.items():
        names = [ALIASES.get(labels[mode][i], labels[mode][i]) for i in range(layer.out_features)]
        original[mode] = layer.cpu().requires_grad_(False)
        layers[mode], report[mode] = train_head(mode, original[mode], names, train, dev)
        save_file(layers[mode].state_dict(), str(OUTPUT/f"{mode}.safetensors"))
    pilot = {}
    for split in ("train", "dev", "test"):
        pilot[split] = []
        for d, rows in subset(split, 0, 16).items():
            for r in rows:
                r["features"] = {"text": rec.text(r["text"])}
                r["baseline_av"] = {}
                for mode, layer in layers.items():
                    x = r.pop(mode)
                    r["baseline_av"][mode] = None if x is None else aligned(
                        original[mode](x).softmax(-1).mean(0).tolist(), report[mode]["names"])
                    r["features"][mode] = None if x is None else aligned(
                        layer(x).softmax(-1).mean(0).tolist(), report[mode]["names"])
            pilot[split].extend(rows)
            write_json(FEATURES/split/f"{d}.json", dict(text_model=text, rows=rows))
    for mode in layers:
        present = [r for r in pilot["test"] if r["baseline_av"][mode]]
        report[mode]["baseline_test"] = metrics([LABELS.index(r["label"]) for r in present],
            [torch.tensor(r["baseline_av"][mode]).argmax().item() for r in present])
    write_json(OUTPUT/"speech_calibration.json", calibrate(pilot["dev"], pilot["test"]))
    subprocess.run([sys.executable, "-m", "empath.train", "--features", str(FEATURES),
                    "--output", str(OUTPUT), "--balance", "--sweep", "--epochs", "80",
                    "--patience", "15", "--lr", "0.005", "0.01", "--seed", "42"], check=True)
    report["sha256"] = {name: sha256((OUTPUT/name).read_bytes()).hexdigest() for name in
                        ("face.safetensors", "speech.safetensors", "speech_calibration.json",
                         "fusion.pt", "gnn.pt")}
    write_json(OUTPUT/"heads.json", report)


if __name__ == "__main__":
    main()
