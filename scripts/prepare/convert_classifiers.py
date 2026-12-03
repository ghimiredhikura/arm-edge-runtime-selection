"""Prepare Float32 MNN and NCNN artifacts from the common ONNX classifier graphs."""

import argparse
from hashlib import file_digest
from importlib.metadata import version
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory


def checksum(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def convert_mnn(source, destination):
    import _tools

    if version("MNN") != "3.6.2":
        raise ValueError("Use the pinned MNN 3.6.2 converter")
    _tools.mnnconvert(["mnnconvert", "-f", "ONNX", "--modelFile", str(source),
                      "--MNNModel", str(destination), "--bizCode", "fgcs-upgrade"])


def convert_ncnn(source, output, pnnx):
    with TemporaryDirectory() as scratch:
        work = Path(scratch)
        frozen = work / source.name
        shutil.copy2(source, frozen)
        with (output / (source.stem + ".log")).open("wb") as log:
            command = [str(pnnx), str(frozen), "inputshape=[1,3,224,224]", "fp16=0",
                       f"ncnnparam={source.stem}.param", f"ncnnbin={source.stem}.bin"]
            subprocess.run(command, cwd=work, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=400)
        paths = [output / (source.stem + suffix) for suffix in (".param", ".bin")]
        for generated in paths:
            shutil.copy2(work / generated.name, generated)
    return paths


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("assets", type=Path)
    p.add_argument("pnnx", type=Path)
    p.add_argument("models", nargs="+")
    args = p.parse_args()
    root = args.assets.resolve()
    record = {}
    for engine in ("mnn", "ncnn"):
        (root / "converted" / engine).mkdir(exist_ok=True, parents=True)
    for name in args.models:
        model = root / "models" / (name + ".onnx")
        info = {"source_sha256": checksum(model), "artifacts": {}, "failures": {}}
        for engine in ("mnn", "ncnn"):
            try:
                out = root / "converted" / engine
                if engine == "mnn":
                    generated = out / (name + ".mnn")
                    convert_mnn(model, generated)
                    artifacts = [generated]
                else:
                    artifacts = convert_ncnn(model, out, args.pnnx.resolve())
                if any(p.stat().st_size == 0 for p in artifacts):
                    raise ValueError("Converter emitted an empty artifact")
                info["artifacts"][engine] = {p.name: checksum(p) for p in artifacts}
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
                info["failures"][engine] = str(error)
        record[name] = info
        print(name, list(info["artifacts"]), info["failures"], flush=True)
    (root / "converted/model-conversion.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
