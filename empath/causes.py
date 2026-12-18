"""Rank observable preceding or concurrent statements using ECF 2.0 pair labels."""
import json
import re
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from .dataset import write_json
from .graph import topics

MODEL = Path("models/cause_ranker.json")


def pair_features(rows, target, source):
    a, b = rows[target], rows[source]
    words = lambda s: set(re.findall(r"[a-z]+", s.lower()))
    x, y = words(a["text"]), words(b["text"])
    return [float(target == source), 1/(1+target-source), float(a["speaker"] == b["speaker"]),
            len(x & y)/max(1, len(x | y)), float(bool(set(topics(a["text"])) & set(topics(b["text"])))),
            min(len(y), 40)/40]


def candidates(rows, target):
    return range(max(0, target-6), target+1)


def examples(path):
    features, labels = [], []
    for dialogue in json.loads(path.read_text()):
        pairs = {(int(a.split("_")[0]), int(b)) for a, b in dialogue["emotion-cause_pairs"]}
        rows = dialogue["conversation"]
        for i, row in enumerate(rows):
            if row["emotion"] == "neutral":
                continue
            for j in candidates(rows, i):
                features.append(pair_features(rows, i, j))
                labels.append((row["utterance_ID"], rows[j]["utterance_ID"]) in pairs)
    return features, labels


def rank(rows, target, model):
    ranked = [(np.dot(model["weights"], pair_features(rows, target, j)) + model["bias"], j)
              for j in candidates(rows, target)]
    return sorted(ranked, reverse=True)


if __name__ == "__main__":
    root = Path("data/ECF/SemEval-2024")
    if not (root/"Subtask_2_train.json").exists():
        from huggingface_hub import snapshot_download
        snapshot_download("NUSTM/ECF", repo_type="dataset", allow_patterns=["SemEval-2024/Subtask_2_*.json"],
                          local_dir=root.parent)
    x, y = examples(root/"Subtask_2_train.json")
    model = LogisticRegression(max_iter=500).fit(x, y)
    x, y = examples(root/"Subtask_2_test.json")
    write_json(MODEL, dict(weights=model.coef_[0].tolist(), bias=model.intercept_[0],
                           test_candidate_pairs=len(y), average_precision=average_precision_score(y, model.decision_function(x))))
