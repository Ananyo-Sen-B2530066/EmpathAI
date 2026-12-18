"""Export the selected MELD checkpoint without duplicating frozen base weights."""
from pathlib import Path
from shutil import copyfile

import torch
from safetensors.torch import load_file, save_file

from empath.recognition import Recognizers, UI_MODELS, TUNED_LAYERS


def export():
    source = Path("models/meld_refresh")
    full = load_file(str(source/"text/model.safetensors"))
    UI_MODELS.mkdir(parents=True, exist_ok=True)
    target = UI_MODELS/"text.safetensors"
    tmp = UI_MODELS/"candidate.safetensors"
    save_file({k: v for k, v in full.items() if k.startswith(TUNED_LAYERS)}, str(tmp))
    rec = Recognizers(str(tmp))
    rec.device = "cpu"
    rebuilt = rec.language[1].state_dict()
    if full.keys() != rebuilt.keys() or any(not torch.equal(full[k], rebuilt[k]) for k in full):
        raise ValueError("Reconstructed model differs from round 1")
    tmp.replace(target)
    for name in ("fusion.pt", "gnn.pt"):
        checkpoint = torch.load(source/name, map_location="cpu", weights_only=True)
        if Path(checkpoint["text_model"]) != source/"text":
            raise ValueError(f"Wrong text encoder for {name}")
        checkpoint["text_model"] = target.as_posix()
        torch.save(checkpoint, UI_MODELS/name)
    copyfile(source/"metrics.json", UI_MODELS/"metrics.json")
    print(f"Verified {len(full)} tensors. Exported {target.stat().st_size:,} bytes of tuned layers.")


if __name__ == "__main__":
    export()
