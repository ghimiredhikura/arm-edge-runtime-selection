"""Prepare the exact ImageNet, COCO or WIDER FACE validation inputs."""

import argparse
import csv
from hashlib import sha256
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from random import Random
from zipfile import ZipFile

from download_assets import fetch, checksum


SEED = 89108
COUNT = 240
COCO = "https://s3.amazonaws.com/images.cocodataset.org/val2017"


def write(path, obj):
    if path.name == "manifest.json" and path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != obj:
            raise ValueError(f"Prepared subset differs from the published selection: {path}")
        return
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def export_coco(source, out):
    with ZipFile(source / "coco-annotations.zip") as z:
        dataset = json.loads(z.read("annotations/instances_val2017.json"))
    chosen = sorted(Random(SEED).sample(sorted(dataset["images"], key=lambda p: p["id"]), COUNT),
                    key=lambda p: p["id"])
    selected = {p["id"] for p in chosen}
    expected = {row["file_name"]: row["sha256"]
                for row in json.loads((out / "manifest.json").read_text(encoding="utf-8"))["images"]}

    def download(entry):
        name = entry["file_name"]
        path = out / name
        fetch(f"{COCO}/{name}", path, expected[name])
        with path.open("rb") as f:
            if f.read(2) != b"\xff\xd8":
                raise ValueError(f"{name} is not a JPEG")
        return {"id": entry["id"], "file_name": name, "sha256": checksum(path)}

    with ThreadPoolExecutor(max_workers=12) as pool:
        images = list(pool.map(download, chosen))
    dataset["annotations"] = [row for row in dataset["annotations"] if row["image_id"] in selected]
    dataset["images"] = chosen
    categories = sorted(row["id"] for row in dataset["categories"])
    write(out / "manifest.json", {"seed": SEED, "dataset": "COCO val2017",
                                 "images": images, "category_ids": categories})
    write(out / "ground-truth.json", dataset)


def face_labels(path):
    with ZipFile(path) as z:
        seed = next(name for name in z.namelist() if name.endswith("wider_face_val_bbx_gt.txt"))
        lines = iter(z.read(seed).decode().splitlines())
        result = {}
        for name in lines:
            count = int(next(lines).strip())
            rows = [next(lines).split() for _ in range(max(1, count))]
            result[name.strip()] = [dict(bbox=list(map(int, row[:4])), invalid=int(row[7]) != 0)
                                    for row in rows[:count] if all(int(v) > 0 for v in row[2:4])]
        return result


def export_wider(source, out):
    labels = face_labels(source / "wider-face-annotations.zip")
    chosen = sorted(Random(SEED).sample(sorted(labels), COUNT))
    images, ground_truth, annotations = [], [], []
    with ZipFile(source / "wider-face-val.zip") as z:
        members = {name.split("/images/", 1)[1]: name for name in z.namelist()
                   if name.endswith(".jpg") and "/images/" in name}
        for image_id, name in enumerate(chosen, 1):
            target = out / name
            target.parent.mkdir(exist_ok=True, parents=True)
            target.write_bytes(z.read(members[name]))
            images.append({"file_name": name, "id": image_id, "sha256": checksum(target)})
            ground_truth.append({"file_name": name, "id": image_id})
            for row in labels[name]:
                box = row["bbox"]
                annotations.append(dict(id=len(annotations)+1, image_id=image_id, category_id=1,
                                        bbox=box, area=box[2]*box[3], iscrowd=int(row["invalid"])))
    categories = [{"id": 1, "name": "face"}]
    write(out / "manifest.json", {"seed": SEED, "category_ids": [1], "images": images,
                                 "dataset": "WIDER FACE validation subset"})
    write(out / "ground-truth.json", dict(images=ground_truth, annotations=annotations, categories=categories,
                                        info={"description": "Subset evaluation ignoring invalid boxes"}))


def tensor(image):
    import cv2
    import numpy as np

    height, width = image.shape[:2]
    shorter = min(height, width)
    size = int(width * 256 / shorter), int(height * 256 / shorter)
    resized = cv2.resize(image, size, interpolation=cv2.INTER_LINEAR)
    y, x = ((side - 224) // 2 for side in resized.shape[:2])
    rgb = resized[y:y + 224, x:x + 224, ::-1].astype(np.float32) / np.float32(255)
    rgb -= np.array([.485, .456, .406], dtype=np.float32)
    rgb /= np.array([.229, .224, .225], dtype=np.float32)
    return rgb.transpose(2, 0, 1)


def prepare_imagenet(images, output, assets):
    import cv2
    import numpy as np

    metadata = json.loads((assets / "imagenet-tensors.json").read_text(encoding="utf-8"))
    with (assets / "imagenet.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    names = [row["image"] for row in rows]
    keys = [Path(name).stem.lower() for name in names]
    expected = set(keys)
    if len(keys) != metadata["count"] or len(expected) != len(keys):
        raise ValueError("The image manifest contains missing or duplicate IDs")
    found = {}
    for image in images.rglob("*"):
        key = image.stem.lower()
        if key in expected and image.suffix.lower() in {".jpg", ".jpeg"} and image.is_file():
            if key in found:
                raise ValueError(f"Duplicate image ID {key}")
            found[key] = image
    if expected != found.keys():
        raise ValueError(f"Missing {len(expected - found.keys())} validation JPEGs")
    inputs = np.empty(metadata["shape"], dtype=np.float32)
    for index, key in enumerate(keys):
        image = cv2.imdecode(np.fromfile(found[key], dtype=np.uint8),
                             cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if image is None:
            raise ValueError(f"Cannot decode {names[index]}")
        inputs[index] = tensor(image)
    if sha256(memoryview(inputs)).hexdigest() != metadata["tensor_sha256"]:
        raise ValueError("Prepared tensor checksum differs. Check the input images and OpenCV version.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        np.savez(stream, tensors=inputs, labels=[int(row["label"]) for row in rows],
                 images=names, seed=metadata["seed"])
    print(f"Wrote {len(names)} verified inputs to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="kind", required=True)
    imagenet = commands.add_parser("imagenet")
    imagenet.add_argument("images", type=Path)
    imagenet.add_argument("output", type=Path)
    for kind in ("coco", "wider"):
        command = commands.add_parser(kind)
        command.add_argument("directory", type=Path, help="Directory with the pinned detector archives")
    args = parser.parse_args()
    if args.kind == "imagenet":
        prepare_imagenet(args.images, args.output, Path(__file__).resolve().parents[2] / "assets")
        return
    folder = args.directory / args.kind
    folder.mkdir(exist_ok=True)
    (export_coco if args.kind == "coco" else export_wider)(args.directory, folder)
    print(f"Saved {args.kind} validation subset to {folder}")


if __name__ == "__main__":
    main()
