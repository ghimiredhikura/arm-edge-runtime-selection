# Models and inputs

These assets are needed for new device measurements. The offline replay uses the bundled measurements.

## Models

Run from the repository root.

```sh
python scripts/prepare/download_assets.py models
```

The [download manifest](../assets/public-downloads.json) records the sources, terms, and SHA-256 checksums of the three classifier checkpoints and two detector graphs. Use `--check` to verify existing downloads. Supply the six ONNX graphs listed in the [model manifest](../assets/model-manifest.csv) under `assets/models/`. Use files with matching hashes for an exact rerun.

## Validation inputs

Obtain the ImageNet validation JPEGs from the [official ImageNet challenge on Kaggle](https://www.kaggle.com/competitions/imagenet-object-localization-challenge/data). Sign in and accept the competition terms to access the files. The [image list](../assets/imagenet.csv) specifies the subset and order. Use the NumPy and OpenCV versions in the [CPU requirements](../requirements/arm-cpu.txt) to prepare the tensors.

```sh
python scripts/prepare/prepare_inputs.py imagenet /path/to/imagenet-validation assets/inputs.npz
```

The script checks [tensor contents](../assets/imagenet-tensors.json). Device plans that pin the NPZ file also check its serialized hash.

Prepare the detector subsets under the [COCO terms](https://cocodataset.org/dataset/termsofuse.htm) and [WIDER FACE terms](https://mmlab.ie.cuhk.edu.hk/projects/WIDERFace/index.html).

```sh
python scripts/prepare/download_assets.py detector-data
python scripts/prepare/prepare_inputs.py coco assets/applications/datasets
python scripts/prepare/prepare_inputs.py wider assets/applications/datasets
```

## Runtime artifacts

Use [host export pins](../requirements/host-export.txt), CPU PyTorch wheels, and timm 1.0.31, safetensors 0.8.0, [ONNX Runtime 1.32.0](devices.md#onnx-runtime-1320), OpenCV, and MNN. Set `PNNX` to the [PNNX 20261020](https://github.com/pnnx/pnnx/releases/tag/20261020) executable.

```sh
python scripts/prepare/export_public_classifiers.py . --models mobilenet_v3_small repvit_m0_9 convnext_tiny --exec
python scripts/prepare/convert_classifiers.py assets "$PNNX" mobilenet_v2 shufflenet_v2_x1_0 squeezenet1_1 efficientnet_b0 resnet18 resnet50
python scripts/prepare/convert_classifiers.py assets/public-classification "$PNNX" mobilenet_v3_small repvit_m0_9 convnext_tiny
python scripts/prepare/repair_opencv.py .
```

Place the qualified opset-17 OpenCV graphs in `assets/public-classification/overrides/opencv/` using the model filenames in `models/`. For NCNN ConvNeXt-Tiny, convert the TorchScript export with PNNX using `inputshape=[1,3,224,224]` and `fp16=0` and stage the model's `.param` and `.bin` in `assets/public-classification/converted/ncnn/`.

In a separate environment with the [LiteRT export pins](../requirements/host-litert-converter.txt) and JAX/JAXlib 0.10.2, run `python scripts/prepare/export_litert.py . mobilenet_v3_small repvit_m0_9 convnext_tiny`. Qualify the regenerated artifacts on the target before timing.
