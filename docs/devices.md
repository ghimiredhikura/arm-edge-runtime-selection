# Device setup

Prepare the [models and inputs](assets.md) first. Run from the repository root and use a fresh output directory for each repeat.

## Environments

**Raspberry Pi.** Use 64-bit Debian 13 or Raspberry Pi OS with Python 3.13 and `vcgencmd`.

```sh
python3.13 -m venv .venv-cpu
. .venv-cpu/bin/activate
python -m pip install --only-binary=:all: -r requirements/arm-cpu.txt
```

**Jetson CPU.** Use the ARM64 container with four visible cores.

```sh
docker build -f Dockerfile.arm64 -t arm-edge-cpu .
docker run --rm -it --runtime=runc --cpuset-cpus 0-3 \
  --user "$(id -u):$(id -g)" --env HOME=/tmp \
  --mount "type=bind,src=$PWD,dst=/study" \
  --mount "type=bind,src=/sys/firmware/devicetree/base/model,dst=/run/fgcs-board-model,readonly" \
  --workdir /study arm-edge-cpu sh
```

**Jetson GPU.** Use host Python with TensorRT and NumPy in MAXN. The Nano uses JetPack 4.6.1 and TensorRT 8.2.1.8. The Orin uses JetPack 5.1.2 and TensorRT 8.5.2.2.

**Windows mini PC.** Use Python 3.12 with a CUDA-compatible driver. Install the [CUDA requirements](../requirements/mini-cuda.txt) and check the provider before running the README command.

```powershell
python -m pip install -r requirements/mini-cuda.txt
python -c "import onnxruntime as ort; assert ort.__version__ == '1.32.0' and 'CUDAExecutionProvider' in ort.get_available_providers()"
```

### ONNX Runtime 1.32.0

The requirements files install wheels from PyPI. Use [onnxruntime 1.32.0](https://pypi.org/project/onnxruntime/1.32.0/) for CPU runs and [onnxruntime-gpu 1.32.0](https://pypi.org/project/onnxruntime-gpu/1.32.0/) with the pinned CUDA dependencies for the Windows GPU runs. Use separate environments for the two packages.

To install only the CPU runtime in a fresh environment and verify the pin, run:

```sh
python -m pip install --index-url https://pypi.org/simple --only-binary=:all: onnxruntime==1.32.0
python -c "import onnxruntime as ort; assert ort.__version__ == '1.32.0'; print(ort.get_available_providers())"
```

See the [ONNX Runtime documentation](https://onnxruntime.ai/docs/) for supported platforms and execution providers.

## Pi 3B+

The launchers require a 1.4 GHz CPU ceiling. They cap the CPU at 1.0 GHz during timing and restore the starting ceiling on exit.

```sh
mkdir -p runs/pi3/subset
sudo sh scripts/launch/run_pi3_subset.sh "$(id -un)" "$PWD" "$PWD/runs/pi3/subset"
```

For `run_pi3_expanded.sh`, use `core` for the smaller CPU extension or `full` for the expanded matrix. For `full`, stage `public-classification/`, `applications/`, `tvm-inputs/`, `yolox-ncnn/`, and `yolox-reference/` in the run directory's `assets/`. Generate `yolox-reference.sha256` there with `sha256sum yolox-reference/*.npz > yolox-reference.sha256`. Stage `legacy-bundle/` alongside that asset directory.

## Additional measurements

Set `BOARD` to the device identifier, such as `pi4`, `nano`, or `orin`. When an Orin launcher requires `FGCS_ORIN_RELEASED=yes`, set it after reserving the device for timing.

| Measurement | Command |
| --- | --- |
| Public classifiers and serial detectors | `sh scripts/launch/run_followon.sh "$BOARD" "$PWD" "$PWD/runs/$BOARD/followon"` |
| TVM controls | `FGCS_ORIN_RELEASED=yes sh scripts/launch/run_tvm.sh "$BOARD" "$PWD" "$PWD/runs/$BOARD/tvm"` |
| Native TensorRT classifiers | `FGCS_ORIN_RELEASED=yes sh scripts/launch/run_native_jetson.sh "$BOARD" "$PWD" "$PWD/runs/$BOARD/tensorrt"` |
| Paddle Lite, Tengine Lite, and Arm NN | `FGCS_ORIN_RELEASED=yes sh scripts/launch/run_legacy_cpu.sh "$BOARD" "$LEGACY_BUNDLE" "$PWD/runs/$BOARD/legacy" "$PWD/assets/inputs.npz"` |

To analyze fresh common CPU runs, collect their outputs under `COLLECTED/pi4/`, `COLLECTED/nano/`, and `COLLECTED/orin/`. Run `python scripts/analysis/analyze_cpu.py COLLECTED runs/repeat-anchors.json`.

Generate the TensorRT classifier references before running the native script.

```sh
python scripts/prepare/export_reference_scores.py assets/models assets/inputs.npz assets/native-reference mobilenet_v2 shufflenet_v2_x1_0 resnet18
```

For the additional CPU engines, `python scripts/prepare/fetch_original_engine_kits.py .` downloads the [pinned kits](../assets/runtime-kits.json). Stage the required kits in `$LEGACY_BUNDLE/kits/` and the ONNX and converted models in `$LEGACY_BUNDLE/anchors/`. See [converter commands](../scripts/prepare/convert_legacy_models.sh) for Paddle Lite and Tengine Lite. Stage the public MobileNetV3-Small ONNX and LiteRT exports under `$LEGACY_BUNDLE/armnn/` for the Arm NN comparison.

For matched YOLOX, run `sh scripts/launch/run_matched_yolox.sh LANE BOARD assets/applications OUTPUT STANDARD_RUN ARTIFACT`. Use the standard detector run as `STANDARD_RUN`. For `cpu`, make the NCNN artifact with `python scripts/prepare/convert_yolox_ncnn.py GRAPH "$PNNX" ARTIFACT`. For `gpu`, build the FP32 plan with `python3 scripts/benchmarks/yolox_runtime.py GRAPH ARTIFACT`. Generate the native input references with [prepare_native_reference.py](../scripts/prepare/prepare_native_reference.py) and set `FGCS_NATIVE_REFERENCE` to its output. Use `assets/applications/models/yolox.onnx` for `GRAPH`.

Run the fixed-graph runtime controls on Pi 3B+, Pi 4B, or Orin with `python scripts/benchmarks/runtime_mechanisms.py "assets/plans/runtime-controls/$BOARD.json" "runs/$BOARD/runtime-controls"`. Use the 1.0 GHz CPU ceiling on Pi 3B+. For the matched classifiers and the ConvNeXt-Tiny repeat, see the [matched CPU launcher](../scripts/launch/run_matched_cpu.sh).

## Profiling and service

Use the [board plans](../assets/plans/) to stage matching artifacts. Set `RUN` to `selection-budget-v1` or `selection-budget-swap-v1`.

1. On each target, run `python scripts/benchmarks/selection_budget_measure.py PLAN OUTPUT profile`. Collect the outputs and their plans (named `inputs.json`) under `STUDY/evidence/$RUN/BOARD/`.
2. Copy the contents of `data/` to `STUDY/results/`, then run `python scripts/analysis/selection_budget_analysis.py freeze STUDY --run "$RUN"`.
3. Put the generated `frozen-plan.json` in each target's output and run the `held-out` phase. Collect the outputs and run `score` with the same arguments as `freeze`.

Use `python scripts/benchmarks/live_shortlist.py PLAN OUTPUT` with the [live plans](../evidence/live-shortlist-v1/). For Pi 3B+ plans with `swap_policy` set to `record-only`, use the 1.0 GHz ceiling and set `FGCS_PI_SWAP_GUARD=0`.

For the ARM service trials, use `sh scripts/launch/run_vision_validation.sh BOARD LANE SESSION assets/applications REFERENCES ARTIFACT OUTPUT PYTHON`. Run `first` and `repeat` at least six hours apart. The launcher sets arrival rates and deadlines. For the mini-PC LAN trials, use `python scripts/benchmarks/vision_service.py serve` and `python scripts/benchmarks/vision_service.py client` with the same experiment-specific `FGCS_VISION_TOKEN` on both peers. Use the README's request settings and run both `steady` and `burst`.
