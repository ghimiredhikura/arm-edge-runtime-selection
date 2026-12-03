#!/bin/sh
set -eu
study=$1
env="$study/.env"
kit="$env/original-engine-kits"
out="$study/assets/legacy-runtimes"
mkdir -p "$out/tengine" "$out/paddle-lite"
case "$2" in
    tengine)
        converter="$kit/tengine-converter/squashfs-root/AppRun"
        for model in mobilenet_v2 shufflenet_v2_x1_0 resnet18; do
            "$converter" -f onnx -m "$study/assets/models/$model.onnx" -o "$out/tengine/$model.tmfile" \
                > "$out/tengine/$model.log" 2>&1 || true
        done
        ;;
    paddle)
        uv="$env/uv/uv-x86_64-unknown-linux-gnu/uv"
        python="$env/wsl-lite312/bin/python"
        export UV_CACHE_DIR="$env/uv-cache"
        test -x "$env/wsl-paddle-export/bin/python" || "$uv" venv --python "$python" "$env/wsl-paddle-export"
        "$uv" pip install --python "$env/wsl-paddle-export/bin/python" --only-binary :all: \
            'x2paddle==1.6.0' 'paddlepaddle==2.6.2' 'numpy==1.26.4' 'onnx==1.17.0' \
            'setuptools==80.9.0' 'protobuf==4.25.8' 'six==1.17.0' requests
        export LD_LIBRARY_PATH="$env/wsl-lite312/lib/python3.12/site-packages/torch/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        for model in mobilenet_v2 shufflenet_v2_x1_0 resnet18; do
            work="$out/paddle-lite/$model"
            "$env/wsl-paddle-export/bin/x2paddle" --framework=onnx --model="$study/assets/models/$model.onnx" \
                --save_dir="$work" > "$out/paddle-lite/$model.log" 2>&1 || continue
            "$kit/opt_linux" --model_dir="$work/inference_model" --valid_targets=arm --enable_fp16=false \
                --optimize_out="$out/paddle-lite/$model" >> "$out/paddle-lite/$model.log" 2>&1 || true
        done
        ;;
    *) exit 2 ;;
esac
