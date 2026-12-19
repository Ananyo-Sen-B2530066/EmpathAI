"""Check runtime media scores against the cached MELD pilot after training."""
import json
from pathlib import Path

import torch

from empath.graphrag.tone import load_speech_calibration
from empath.recognition import runtime_dir
from empath.workflow import Assistant


def main():
    directory = runtime_dir()
    assistant = Assistant(directory)
    rec = assistant.recognizers
    calibration = json.loads((directory/"speech_calibration.json").read_text())
    if load_speech_calibration()["temperature"] != calibration["temperature"]:
        raise ValueError("Check EMPATH_SPEECH_CALIBRATION: wrong temperature")
    checked = 0
    for file in sorted(Path("data/meld_av/test").glob("*.json")):
        rows = json.loads(file.read_text())["rows"]
        baseline = Path("data/features/test")/file.name
        if baseline.exists():
            for old, new in zip(json.loads(baseline.read_text())["rows"], rows, strict=True):
                if any(old[k] != new[k] for k in ("id", "text", "speaker", "label")):
                    raise ValueError(f"Different test turns in {file}")
                for mode, scores in new["features"].items():
                    if (old["features"][mode] is None) != (scores is None):
                        raise ValueError(f"Changed {mode} availability: {new['media']}")
        for row in rows:
            if not all(row["features"].values()):
                continue
            actual = rec.extract(row["text"], row["media"])
            for mode, expected in row["features"].items():
                torch.testing.assert_close(torch.tensor(actual[mode]), torch.tensor(expected),
                                           atol=1e-4, rtol=1e-4, msg=f"{mode}: {row['media']}")
            checked += 1
            break
    if checked != 16:
        raise ValueError(f"Expected one complete example from each of 16 dialogues, got {checked}")
    print(f"{directory}: verified text, face and speech on {checked} MELD clips")


if __name__ == "__main__":
    main()
