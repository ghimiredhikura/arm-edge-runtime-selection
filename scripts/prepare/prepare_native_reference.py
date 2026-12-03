"""Generate TensorRT references on the exact native OpenCV input tensors."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

from detection import model_input, predictor, sha


def prepared(dataset, entry):
    jpeg = dataset / entry["file_name"]
    if sha(jpeg) != entry["sha256"]:
        raise ValueError("JPEG does not match the COCO subset")
    image = cv2.imread(str(jpeg))
    return model_input(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), 640, 114)[0]


def tensor_digest(value):
    return sha256(value.tobytes()).hexdigest()


def prepare(assets, output):
    dataset = assets / "datasets/coco"
    manifest = dataset / "manifest.json"
    entries = json.loads(manifest.read_text())["images"]
    if len(entries) != 240:
        raise ValueError("Expected the complete 240-image COCO subset")
    folder = output / "native-tensors"
    folder.mkdir(parents=True)
    hashes = {}
    for i, entry in enumerate(entries):
        value = prepared(dataset, entry)
        np.save(str(folder / "{:04d}.npy".format(i)), value)
        hashes[str(entry["id"])] = tensor_digest(value)
    return dict(tensors=hashes, opencv=cv2.__version__, manifest_sha256=sha(manifest),
                graph_sha256=sha(assets / "models/yolox.onnx"))


def references(assets, output, canonical):
    dataset = assets / "datasets/coco"
    manifest = dataset / "manifest.json"
    graph = assets / "models/yolox.onnx"
    index = json.loads((output / "inputs.json").read_text())
    if index["manifest_sha256"] != sha(manifest) or index["graph_sha256"] != sha(graph):
        raise ValueError("Native preparation used a different detector benchmark")
    entries = json.loads(manifest.read_text())["images"]
    evaluate = predictor("onnxruntime", graph, 1)
    matches = 0
    changed = []
    folder = output / "references"
    folder.mkdir()
    for i, entry in enumerate(entries):
        reference_file = folder / "{:04d}.npz".format(i)
        expected = index["tensors"][str(entry["id"])]
        if tensor_digest(prepared(dataset, entry)) == expected:
            reference_file.symlink_to(canonical / reference_file.name)
            matches += 1
        else:
            native = np.load(output / "native-tensors" / "{:04d}.npy".format(i), allow_pickle=False)
            if tensor_digest(native) != expected:
                raise ValueError("Native input changed between preparation and evaluation")
            np.savez(str(reference_file), **evaluate(native))
            changed.append(entry["id"])
        if (i + 1) % 40 == 0:
            print("Prepared {} reference outputs ({} recomputed)".format(i + 1, len(changed)), flush=True)
    return dict(images=len(entries), bitwise_matched_native_inputs=matches, recomputed_native_inputs=changed,
                canonical_opencv=cv2.__version__, native_opencv=index["opencv"],
                manifest_sha256=sha(manifest), graph_sha256=sha(graph), input_index_sha256=sha(output / "inputs.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "reference"))
    parser.add_argument("assets", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--canonical", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(4)
    if args.phase == "prepare":
        value = prepare(args.assets, args.folder)
        target = "inputs.json"
    else:
        if not args.canonical or len(list(args.canonical.glob("*.npz"))) != 240:
            parser.error("Provide the established reference cache")
        value = references(args.assets, args.folder, args.canonical)
        target = "complete.json"
    (args.folder / target).write_text(json.dumps(value, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
