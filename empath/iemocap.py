"""Import a licensed IEMOCAP release into a separate feature directory."""
import argparse
import re
from pathlib import Path

from .dataset import write_json
from .recognition import Recognizers, TEXT

EMOTIONS = {"ang": "anger", "hap": "joy", "exc": "joy", "sad": "sadness", "neu": "neutral",
            "fea": "fear", "sur": "surprise", "dis": "disgust"}


def prepare(root, output):
    recognizers = Recognizers()
    for session in range(1, 6):
        folder = root/f"Session{session}"
        split = {4: "dev", 5: "test"}.get(session, "train")
        files = sorted((folder/"dialog/EmoEvaluation").glob("Ses*.txt"))
        if not files:
            raise ValueError(f"No emotion annotations found under {folder}")
        for annotation in files:
            name = annotation.stem
            dest = output/split/f"{name}.json"
            if dest.exists():
                continue
            transcript = {}
            for line in (folder/"dialog/transcriptions"/annotation.name).read_text().splitlines():
                m = re.match(r"(\S+) \[[^]]+\]:\s*(.*)", line)
                if m:
                    transcript[m[1]] = m[2]
            turns = []
            for line in annotation.read_text().splitlines():
                m = re.match(r"\[([\d.]+)\s*-\s*[\d.]+\]\s+(\S+)\s+(\w+)", line)
                if not m or m[3] not in EMOTIONS:
                    continue
                utt = m[2]
                wav = folder/"sentences/wav"/name/f"{utt}.wav"
                text = transcript[utt]
                turns.append(dict(id=utt, start=float(m[1]), speaker=f"Session{session}:{utt.split('_')[-1][0]}",
                                  text=text, label=EMOTIONS[m[3]], media=str(wav),
                                  features=recognizers.extract(text, wav, video=False)))
            if turns:
                write_json(dest, dict(text_model=TEXT, rows=sorted(turns, key=lambda r: r["start"])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, default=Path("data/iemocap_features"))
    args = parser.parse_args()
    prepare(args.root, args.output)
