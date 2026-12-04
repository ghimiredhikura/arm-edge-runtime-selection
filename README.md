# When Runtime Choices Transfer Across ARM Edge Deployments

This project tests whether an inference runtime chosen on one ARM edge deployment remains competitive when the board, model, or CPU allocation changes. The repository includes benchmark code and measurements from Raspberry Pi 3B+, Raspberry Pi 4B, Jetson Nano, and Jetson AGX Orin, plus YOLOX service measurements from a Windows mini PC.

## Reproduce the paper on a workstation

From the repository root, use Python 3.12 or 3.13 in an active environment.

```sh
python -m pip install -r requirements/analysis.txt
python reproduce.py
```

The replay uses the bundled measurements and runs offline on a CPU after installation. It checks the main results and writes Figures 3–6, table inputs, and analysis reports to `build/`.

![Figure 2. Source ranking and target profiling in Session A, followed by scoring with independent target timings in Session B.](docs/figure-2.png)

**Figure 2.** Runtime selection and scoring.

## Main results

The two worker-budget comparisons count choices within 10% of the fastest eligible runtime. The last column counts targets that reach the margin on both live launches.

| Profiling policy | Matched worker time | Swap permitted | Both live launches |
| --- | ---: | ---: | ---: |
| Reuse source winner | 11/30 | 9/36 | — |
| Source top two | 14/30 | 14/36 | 1/8 |
| Generic pair | 24/30 | 30/36 | 7/8 |
| Source leader and unranked candidate | 24/30 | 30/36 | — |
| Short target screen | 24/30 | 30/36 | 3/8 |
| Random pair (expected) | 11.1/30 | 11.4/36 | — |

## Repeat measurements on the devices

Prepare the [models and inputs](docs/assets.md) and [device environments](docs/devices.md), including [ONNX Runtime 1.32.0](docs/devices.md#onnx-runtime-1320). Run the relevant command from the repository root.

| Device | Command |
| --- | --- |
| Raspberry Pi 3B+ | `mkdir -p runs/pi3/expanded && sudo sh scripts/launch/run_pi3_expanded.sh "$(id -un)" "$PWD" "$PWD/runs/pi3/expanded" full` |
| Raspberry Pi 4B | `sh scripts/launch/run_core.sh pi4` |
| Jetson Nano | `sh scripts/launch/run_core.sh nano` inside the ARM64 CPU container |
| Jetson AGX Orin | `sh scripts/launch/run_core.sh orin` inside the ARM64 CPU container |

For the Windows mini PC, run the following in its CUDA environment.

```powershell
python scripts/benchmarks/vision_service.py local assets/applications/datasets/coco runs/mini-pc/steady --graph assets/applications/models/yolox.onnx --engine ort-cuda --threads 4 --requests 600 --rate 2.4 --deadline 450 --pattern steady
```

See the [device recipes](docs/devices.md#additional-measurements) for the other benchmarks.

## Repository layout

- [scripts/](scripts/) groups [asset preparation](scripts/prepare/), [device launchers](scripts/launch/), [benchmark code](scripts/benchmarks/), and [analysis](scripts/analysis/).
- [data/](data/) and [evidence/](evidence/) contain benchmark measurements and traces.
- [assets/](assets/) contains input manifests and benchmark plans.
