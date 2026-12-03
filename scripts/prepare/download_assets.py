"""Fetch pinned public models or detector dataset archives and verify SHA-256."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[2]
CLASSIFIERS = ("mobilenet_v3_small", "repvit_m0_9", "convnext_tiny")


def checksum(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def records(root=ROOT):
    return json.loads((root / "assets/public-downloads.json").read_text(encoding="utf-8"))


def load_classifier(name, root):
    import torch

    record = records(root)["models"][name]
    checkpoint = root / record["path"]
    actual = checksum(checkpoint)
    if actual != record["sha256"]:
        raise ValueError(f"Checkpoint checksum did not match: {name}")
    if name == "repvit_m0_9":
        import timm
        from safetensors.torch import load_file

        model = timm.create_model("repvit_m0_9.dist_300e_in1k", pretrained=False)
        state = load_file(str(checkpoint))
        source = record["terms"]
    else:
        from torchvision import models

        model = getattr(models, name)(weights=None)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        source = record["url"]
    model.load_state_dict(state, strict=True)
    return model.eval(), source, actual


def fetch(url, destination, expected):
    if destination.is_file() and checksum(destination) == expected:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = None
    try:
        with NamedTemporaryFile(dir=destination.parent, suffix=".part", delete=False) as stream:
            partial = Path(stream.name)
            request = Request(url, headers={"User-Agent": "arm-edge-inference-reproducibility"})
            with urlopen(request, timeout=90) as source:
                shutil.copyfileobj(source, stream, length=1024 * 1024)
        if checksum(partial) != expected:
            raise ValueError(f"SHA-256 mismatch for {destination.name}")
        partial.replace(destination)
    finally:
        if partial is not None:
            partial.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("models", "detector-data"))
    parser.add_argument("names", nargs="*", help="Download only the named entries")
    parser.add_argument("--root", type=Path, default=ROOT, help="Repository or test root")
    parser.add_argument("--check", action="store_true", help="Verify files already staged")
    args = parser.parse_args()
    sources = records(args.root)[args.group]
    selected = args.names or list(sources)
    if not set(selected) <= set(sources):
        parser.error(f"Known entries in {args.group}: {', '.join(sources)}")
    for name in selected:
        record = sources[name]
        target = args.root / record["path"]
        expected = record["sha256"]
        if args.check:
            if not target.is_file() or checksum(target) != expected:
                raise ValueError(f"Missing or mismatched asset: {target}")
        else:
            fetch(record["url"], target, expected)
        print(f"{name}: SHA-256 verified")


if __name__ == "__main__":
    main()
