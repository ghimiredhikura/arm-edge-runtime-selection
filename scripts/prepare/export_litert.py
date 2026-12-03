"""Export the pinned FP32 public classifiers in the LiteRT converter environment."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path

import litert_torch
import torch

from download_assets import CLASSIFIERS, checksum, load_classifier


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("models", nargs="+", choices=CLASSIFIERS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    out = args.root / "assets/public-classification/converted/litert"
    out.mkdir(parents=True, exist_ok=True)
    for name in args.models:
        model, _, checkpoint = load_classifier(name, args.root)
        target = out / f"{name}.tflite"
        litert_torch.convert(model, (torch.zeros(1, 3, 224, 224),)).export(str(target))
        record = dict(checkpoint_sha256=checkpoint, artifact_sha256=checksum(target),
                      converter=version("litert-torch"), jax=version("jax"), torch=torch.__version__)
        target.with_suffix(".json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        print(target, record["artifact_sha256"], flush=True)


if __name__ == "__main__":
    main()
