"""Qualify and time Float32 ARM classifier paths in isolated workers."""

import argparse
import csv
import hashlib
import json
import os
import platform
import random
import shutil
import subprocess
import sys
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from time import perf_counter_ns

import numpy as np


MODELS = ('mobilenet_v2', 'shufflenet_v2_x1_0', 'squeezenet1_1', 'efficientnet_b0', 'resnet18', 'resnet50')
BASE_ENGINES = ('onnxruntime', 'opencv', 'openvino', 'mnn', 'ncnn')
ENGINE_PACKAGES = {'onnxruntime': 'onnxruntime', 'opencv': 'opencv-python-headless',
                   'openvino': 'openvino', 'mnn': 'MNN', 'ncnn': 'ncnn',
                   'litert': 'ai-edge-litert', 'pytorch': 'torch', 'executorch': 'executorch',
                   'tengine': 'tengine', 'paddle_lite': 'paddlelite', 'armnn': 'armnn'}
NATIVE_LIBRARY = {'tengine': 'FGCS_TENGINE_LIBRARY', 'paddle_lite': 'FGCS_PADDLE_LIBRARY',
                  'armnn': 'FGCS_ARMNN_DELEGATE'}
THREADS = (1, 4)
GATE = {'absolute': .002, 'relative_to_max_logit': .001, 'min_top1_agreement': .99,
        'max_accuracy_drop_pp': 1.0}


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def write_csv(path, data, fields):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(data)


def read_setting(path):
    try:
        return Path(path).read_text(encoding='utf-8').strip().rstrip('\0')
    except OSError:
        return None


def telemetry(cpus):
    cpu_path = Path('/sys/devices/system/cpu')
    thermal = Path('/sys/class/thermal')
    return {
        'temperatures_millideg_c': {zone.name: read_setting(zone / 'temp')
                                    for zone in sorted(thermal.glob('thermal_zone*'))},
        'frequencies_khz': {cpu: read_setting(cpu_path / f'cpu{cpu}/cpufreq/scaling_cur_freq')
                            for cpu in cpus},
    }


@contextmanager
def affinity(cpus):
    if not hasattr(os, 'sched_setaffinity'):
        yield
        return
    original = os.sched_getaffinity(0)
    os.sched_setaffinity(0, cpus)
    try:
        yield
    finally:
        os.sched_setaffinity(0, original)


def ort_session(path, threads, *, optimized=True, profile=None, graph=None):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.add_session_config_entry('session.intra_op.allow_spinning', '0')
    options.graph_optimization_level = (ort.GraphOptimizationLevel.ORT_ENABLE_ALL if optimized
                                        else ort.GraphOptimizationLevel.ORT_DISABLE_ALL)
    if profile:
        options.enable_profiling = True
        options.profile_file_prefix = str(profile)
    if graph:
        options.optimized_model_filepath = str(graph)
    session = ort.InferenceSession(str(path), options, providers=['CPUExecutionProvider'])
    if len(session.get_inputs()) != 1 or len(session.get_outputs()) != 1:
        raise ValueError('Expected a classifier with exactly one input and one output')
    name = session.get_inputs()[0].name
    return session, lambda x: session.run(None, {name: x})[0]


def load(engine, path, threads):
    converted = path.parent.parent / 'converted'
    if engine in NATIVE_LIBRARY:
        from legacy_runtimes import load_armnn, load_paddle, load_tengine
        load_native, suffix = {
            'tengine': (load_tengine, '.tmfile'),
            'paddle_lite': (load_paddle, '.nb'),
            'armnn': (load_armnn, '.tflite'),
        }[engine]
        model = converted / engine / path.with_suffix(suffix).name
        if not model.is_file():
            raise FileNotFoundError(model)
        return load_native(model, threads)
    if engine == 'reference':
        return ort_session(path, threads, optimized=False)[1]
    if engine == 'onnxruntime':
        return ort_session(path, threads)[1]
    if engine == 'mnn':
        import MNN

        interpreter = MNN.Interpreter(str(converted / 'mnn' / f'{path.stem}.mnn'))
        session = interpreter.createSession({'backend': 'CPU', 'precision': 'high', 'numThread': threads})
        input_tensor = interpreter.getSessionInput(session)
        output_tensor = interpreter.getSessionOutput(session)
        host_output = MNN.Tensor(output_tensor.getShape(), MNN.Halide_Type_Float, MNN.Tensor_DimensionType_Caffe)

        def predict(x):
            supplied = MNN.Tensor(x.shape, MNN.Halide_Type_Float, x, MNN.Tensor_DimensionType_Caffe)
            input_tensor.copyFrom(supplied)
            interpreter.runSession(session)
            output_tensor.copyToHostTensor(host_output)
            return np.asarray(host_output.getData(), dtype=np.float32).reshape(host_output.getShape())

        return predict
    if engine == 'opencv':
        import cv2

        cv2.setNumThreads(threads)
        cv2.ocl.setUseOpenCL(False)
        net = cv2.dnn.readNetFromONNX(str(path))
        net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

        def predict(x):
            net.setInput(x)
            return net.forward()

        return predict
    if engine == 'ncnn':
        import ncnn

        net = ncnn.Net()
        net.opt.num_threads = threads
        net.opt.use_vulkan_compute = False
        net.opt.use_fp16_packed = False
        net.opt.use_fp16_storage = False
        net.opt.use_fp16_arithmetic = False
        net.opt.use_bf16_storage = False
        prefix = converted / 'ncnn' / path.stem
        if net.load_param(str(prefix.with_suffix('.param'))) or net.load_model(str(prefix.with_suffix('.bin'))):
            raise ValueError(f'NCNN could not load {prefix.name}')
        input_name, = net.input_names()
        output_name, = net.output_names()

        def predict(x):
            extractor = net.create_extractor()
            if extractor.input(input_name, ncnn.Mat(x[0])):
                raise ValueError('NCNN rejected the input tensor')
            code, out = extractor.extract(output_name)
            if code:
                raise ValueError(f'NCNN returned error {code}')
            return np.array(out, copy=True).reshape(1, -1)

        return predict
    if engine == 'litert':
        from ai_edge_litert.interpreter import Interpreter

        model = converted / 'litert' / f'{path.stem}.tflite'
        interpreter = Interpreter(model_path=str(model), num_threads=threads)
        interpreter.allocate_tensors()
        entry, = interpreter.get_input_details()
        exit_tensor, = interpreter.get_output_details()
        shape = tuple(entry['shape'])
        if entry['dtype'] != np.float32 or shape not in {(1, 3, 224, 224), (1, 224, 224, 3)}:
            raise ValueError(f'Unexpected LiteRT input: {entry}')

        def predict(x):
            supplied = x if shape[1] == 3 else np.ascontiguousarray(x.transpose(0, 2, 3, 1))
            interpreter.set_tensor(entry['index'], supplied)
            interpreter.invoke()
            return interpreter.get_tensor(exit_tensor['index'])

        return predict
    if engine in {'pytorch', 'executorch'}:
        import torch

        torch.set_num_threads(threads)
        torch.set_num_interop_threads(1)
        if engine == 'pytorch':
            module = torch.jit.load(str(converted / 'pytorch' / f'{path.stem}.pt'), map_location='cpu').eval()

            def predict(x):
                with torch.inference_mode():
                    return module(torch.from_numpy(x)).detach().numpy()

            return predict
        from executorch.runtime import Runtime

        program = Runtime.get().load_program(converted / 'executorch' / f'{path.stem}.pte')
        method = program.load_method('forward')

        def predict(x):
            # Keep the program alive through all invocations.
            return invoke(program, method, torch.from_numpy(x))

        return predict
    if engine != 'openvino':
        raise ValueError(f'Unknown CPU engine {engine}')
    import openvino as ov

    compiled = ov.Core().compile_model(str(path), 'CPU', {
        'PERFORMANCE_HINT': 'LATENCY', 'NUM_STREAMS': 1, 'INFERENCE_NUM_THREADS': threads,
        'ENABLE_CPU_PINNING': False, 'INFERENCE_PRECISION_HINT': 'f32',
    })
    request = compiled.create_infer_request()
    return lambda x: request.infer({0: x}, share_inputs=False, share_outputs=False)[0]


def invoke(program, method, tensor):
    output, = method.execute([tensor])
    return np.asarray(output)


def output_vector(output):
    vector = np.asarray(output)
    if vector.shape != (1, 1000) or vector.dtype != np.float32 or not np.isfinite(vector).all():
        raise ValueError(f'Expected finite FP32 scores shaped (1,1000); got {vector.shape}, {vector.dtype}')
    return vector[0]


def check(bundle, paths, cpus, directory, engines, engine_paths, thread_counts=THREADS,
          worker_timeout=1800):
    labels, names = (bundle[key] for key in ('labels', 'images'))
    inputs = directory / 'qualification-tensors.npy'
    np.save(inputs, bundle.pop('tensors'))
    output = directory / 'qualification-output.npy'
    summary = []
    details = []

    def logits(engine, path, threads):
        job = dict(engine=engine, model_path=str(path), threads=threads,
                   input_file=str(inputs), validation_output=str(output))
        isolated_call(job, cpus[:threads], timeout=worker_timeout)
        return np.load(output, allow_pickle=False)

    for model, path in paths.items():
        try:
            ref = logits('reference', path, 1)
        except Exception as error:
            summary.append(dict(model=model, engine='reference', threads=1, passed=False, error=str(error)))
            continue
        reference_pred = ref.argmax(axis=1)
        reference_accuracy = float(np.mean(reference_pred == labels))
        for engine in engines:
            for threads in thread_counts:
                status = dict(model=model, engine=engine, threads=threads, passed=False)
                try:
                    got = logits(engine, engine_paths.get((model, engine), path), threads)
                    pred = got.argmax(axis=1)
                    agreement = float(np.mean(pred == reference_pred))
                    drop = float((np.sum(reference_pred == labels) - np.sum(pred == labels)) * 100 / len(labels))
                    max_diff = np.abs(got-ref).max(axis=1)
                    limits = GATE['absolute'] + GATE['relative_to_max_logit'] * np.abs(ref).max(axis=1)
                    correct_logits = bool(np.all(max_diff <= limits))
                    status.update(passed=correct_logits and agreement >= GATE['min_top1_agreement']
                                  and drop <= GATE['max_accuracy_drop_pp'],
                                  output_gate_pass=correct_logits, max_abs_logit_diff=float(max_diff.max()),
                                  top1_agreement=agreement, top1_accuracy=float(np.mean(pred == labels)),
                                  reference_top1_accuracy=reference_accuracy, accuracy_drop_pp=drop)
                    details.extend(dict(model=model, engine=engine, threads=threads, image=name,
                                        label=int(label), reference_top1=int(r), predicted_top1=int(p),
                                        max_abs_logit_diff=float(d), diff_limit=float(limit))
                                   for name,label,r,p,d,limit in zip(names, labels, reference_pred, pred, max_diff, limits))
                except Exception as error:
                    status['error'] = str(error)[-4000:]
                summary.append(status)
                print(f'{model:23} {engine:12} {threads} thread(s): {"PASS" if status["passed"] else "FAIL"}', flush=True)
    write_csv(directory / 'validation.csv', details, (
        'model', 'engine', 'threads', 'image', 'label', 'reference_top1', 'predicted_top1',
        'max_abs_logit_diff', 'diff_limit'))
    inputs.unlink()
    output.unlink(missing_ok=True)
    return summary


def isolated_call(job, cpus, timeout=180):
    # Set affinity before importing any runtime so native thread pools inherit it.
    launch = (
        'import json,os,runpy,sys; '
        'cpus,paths,script=json.loads(sys.argv[1]); '
        'os.sched_setaffinity(0,cpus) if hasattr(os,"sched_setaffinity") else None; '
        'sys.path[:]=paths; sys.argv=[script,"_worker"]; '
        'runpy.run_path(script,run_name="__main__")'
    )
    config = json.dumps([cpus, sys.path, str(Path(__file__).resolve())])
    started = perf_counter_ns()
    child = subprocess.run([sys.executable, '-B', '-c', launch, config], input=json.dumps(job),
                           capture_output=True, text=True, timeout=timeout)
    wall_ns = perf_counter_ns() - started
    if child.returncode:
        raise RuntimeError(f'{job["engine"]} worker exited {child.returncode}: {child.stderr.strip() or child.stdout.strip()}')
    result = next(json.loads(line) for line in child.stdout.splitlines() if line.startswith('{'))
    result['worker_wall_ns'] = wall_ns
    return result


def worker():
    job = json.load(sys.stdin)
    inputs = np.load(job['input_file'], allow_pickle=False, mmap_mode='r' if 'validation_output' in job else None)
    path, threads = Path(job['model_path']), job['threads']
    start = perf_counter_ns()
    if 'optimized' in job:
        session, predict = ort_session(path, threads, optimized=job['optimized'],
                                       graph=job.get('graph'), profile=job.get('trace_prefix'))
    else:
        predict = load(job['engine'], path, threads)
    setup = perf_counter_ns() - start
    if 'validation_output' in job:
        output = np.stack([output_vector(predict(np.array(x[None], copy=True))).copy() for x in inputs])
        np.save(job['validation_output'], output)
        print(json.dumps({'qualified_outputs': int(len(output))}))
        return
    for i in range(job['warmup']):
        predict(inputs[i % len(inputs)])
    before = telemetry(job['cpus'])
    times = []
    for i in range(job['samples']):
        tensor = inputs[i % len(inputs)]
        start = perf_counter_ns()
        result = predict(tensor)
        times.append(perf_counter_ns() - start)
        del result
    after = telemetry(job['cpus'])
    result = dict(setup_ns=setup, before=before, after=after, times=times)
    if sys.platform == 'linux':
        import resource
        result['peak_rss_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if 'trace_prefix' in job:
        outputs = np.stack([output_vector(predict(x)) for x in inputs])
        np.save(job['output_logits'], outputs)
        result['trace'] = session.end_profiling()
    print(json.dumps(result, allow_nan=False))


def timing(directory, paths, inputs, cases, cpus, args, engine_paths):
    if not cases:
        raise ValueError('No paths passed validation')
    rng = random.Random(args.seed)
    schedule = []
    input_file = directory / 'timing_tensors.npy'
    np.save(input_file, inputs)
    attempts = nullcontext()
    if args.guard_pi_timing:
        from rpi_timing_health import guarded_call, settle
    elif args.guard_nano_timing:
        from jetson_timing_health import guarded_call, settle
    elif args.guard_orin_timing:
        from orin_timing_health import guarded_call, settle
    if args.guard_pi_timing or args.guard_nano_timing or args.guard_orin_timing:
        settle()

        attempts = (directory / 'worker-attempts.jsonl').open('x', encoding='utf-8')
    with attempts as attempt_log, (directory / 'timings.csv').open(
        'w', newline='', encoding='utf-8'
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(('model', 'engine', 'threads', 'block', 'position', 'iteration', 'latency_ns'))
        for block in range(1, args.blocks + 1):
            order = sorted(cases)
            rng.shuffle(order)
            for position, (model, engine, threads) in enumerate(order, 1):
                graph = engine_paths.get((model, engine), paths[model])
                job = dict(engine=engine, model_path=str(graph), threads=threads,
                           input_file=str(input_file), warmup=args.warmup, samples=args.samples, cpus=cpus)
                case = dict(model=model, engine=engine, threads=threads, block=block, position=position)
                if attempt_log:
                    result, _ = guarded_call(isolated_call, job, cpus[:threads], attempt_log, case)
                else:
                    result = isolated_call(job, cpus[:threads])
                result = dict(result)
                writer.writerows((model, engine, threads, block, position, i, t)
                                 for i, t in enumerate(result.pop('times'), 1))
                schedule.append(dict(case, **result))
                if attempt_log:
                    stream.flush()
                    print(f'{args.session}: block {block}/{args.blocks}, position {position}/{len(order)} '
                          f'{model} {engine} {threads} thread(s) accepted', flush=True)
            stream.flush()
            print(f'Session {args.session}: block {block}/{args.blocks}', flush=True)
    dump(directory / 'schedule.json', schedule)


def profile(directory, path, inputs, cpus, args):
    summary = []
    input_file = directory / 'timing_tensors.npy'
    np.save(input_file, inputs)
    timing_rows = []
    order = [(threads, optimized) for threads in THREADS for optimized in (False, True)]
    rng = random.Random(args.seed if args.seed is not None else 1729)
    for block in range(1, args.blocks + 1):
        rng.shuffle(order)
        for threads, optimized in order:
            job = dict(engine='onnxruntime', model_path=str(path), threads=threads, optimized=optimized,
                       input_file=str(input_file), warmup=args.warmup, samples=args.samples, cpus=cpus)
            durations = isolated_call(job, cpus[:threads])['times']
            timing_rows.extend(dict(block=block, threads=threads, optimization='all' if optimized else 'disabled',
                                    iteration=i, latency_ns=t) for i, t in enumerate(durations, 1))
    write_csv(directory / 'control_timings.csv', timing_rows, ('block', 'threads', 'optimization', 'iteration', 'latency_ns'))
    for threads in THREADS:
        results = {}
        for optimize in (False, True):
            tier = 'all' if optimize else 'disabled'
            stem = directory / f'{args.model}-{threads}t-{tier}'
            logits = stem.with_suffix('.npy')
            job = dict(engine='onnxruntime', model_path=str(path), threads=threads, optimized=optimize,
                       input_file=str(input_file), warmup=0, samples=0, cpus=cpus, trace_prefix=str(stem),
                       output_logits=str(logits), graph=str(stem.with_suffix('.onnx')))
            trace = Path(isolated_call(job, cpus[:threads])['trace'])
            results[tier] = np.load(logits, allow_pickle=False)
            events = json.loads(trace.read_text(encoding='utf-8'))
            operators = {}
            for event in events:
                if event.get('cat') == 'Node' and event.get('name','').endswith('_kernel_time'):
                    key = event.get('args', {}).get('op_name', 'unknown')
                    item = operators.setdefault(key, dict(calls=0, duration_us=0))
                    item['calls'] += 1
                    item['duration_us'] += event['dur']
            summary.append(dict(threads=threads, optimization=tier, trace=trace.name, operators=operators))
        reference, optimized = results['disabled'], results['all']
        if not np.allclose(reference, optimized, atol=1e-3, rtol=1e-3):
            raise ValueError(f'Profiling control failed numerical parity at {threads} threads')
        if not np.array_equal(reference.argmax(axis=1), optimized.argmax(axis=1)):
            raise ValueError(f'Profiling control failed Top-1 parity at {threads} threads')
    dump(directory / 'operator_summary.json', summary)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=('check', 'run', 'profile'))
    p.add_argument('models', type=Path)
    p.add_argument('inputs', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--preflight', type=Path, help='Directory from check; required for run')
    p.add_argument('--session', choices=('A', 'B', 'C'))
    p.add_argument('--seed', type=int)
    p.add_argument('--cores', default='0,1,2,3')
    p.add_argument('--blocks', type=int, default=6)
    p.add_argument('--warmup', type=int, default=10)
    p.add_argument('--samples', type=int, default=25)
    p.add_argument('--model', choices=MODELS, default='mobilenet_v2')
    p.add_argument('--host-check', action='store_true', help='Mark outputs as a workstation smoke test')
    p.add_argument('--guard-pi-timing', action='store_true',
                   help='Reject worker intervals with voltage or thermal events')
    p.add_argument('--guard-nano-timing', action='store_true',
                   help='Reject Nano worker intervals with thermal or clock-limit events')
    p.add_argument('--guard-orin-timing', action='store_true',
                   help='Reject Orin worker intervals with thermal or clock-limit events')
    p.add_argument('--setup', help='Describe board power supply, cooling and test conditions')
    p.add_argument('--engines', nargs='+', choices=ENGINE_PACKAGES, default=BASE_ENGINES)
    p.add_argument('--models-to-test', nargs='+', default=MODELS)
    p.add_argument('--threads-to-test', nargs='+', type=int, choices=THREADS, default=THREADS)
    p.add_argument('--engine-models', type=Path, help='Directory of approved engine-specific ONNX graphs')
    p.add_argument('--validation-limit', type=int, help='Use a smaller image count for host smoke tests')
    p.add_argument('--qualification-timeout', type=int, default=1800,
                   help='Maximum seconds per qualification worker')
    p.add_argument('--exclude-pi-path', action='append', default=[], metavar='MODEL:ENGINE:THREADS',
                   help='Exclude a path with recorded repeated timing guard failures')
    args = p.parse_args()
    cpus = [int(c) for c in args.cores.split(',')]
    if len(cpus) != 4 or len(set(cpus)) != 4 or min(cpus) < 0:
        p.error('Supply four distinct nonnegative CPU IDs')
    board = read_setting('/proc/device-tree/model') or read_setting('/run/fgcs-board-model')
    is_pi = bool(board and board.startswith('Raspberry Pi'))
    is_nano = board == 'NVIDIA Jetson Nano Developer Kit'
    is_orin = bool(board and 'Jetson AGX Orin' in board)
    if not args.host_check and (platform.system() != 'Linux' or platform.machine() != 'aarch64'
                                or not (is_pi or is_nano or is_orin) or not args.setup):
        p.error('Board collection requires a supported ARM64 board and --setup')
    if hasattr(os, 'sched_getaffinity') and not set(cpus) <= os.sched_getaffinity(0):
        p.error('Requested cores are outside the current affinity mask')
    is_run = args.command == 'run'
    if min(args.samples, args.blocks) <= 0 or args.warmup < 0:
        p.error('Use positive block and sample counts and a nonnegative warm-up count')
    if is_run and (not args.preflight or not args.session or args.seed is None):
        p.error('run requires preflight, session and seed')
    if args.guard_pi_timing and (not is_pi or not is_run or args.host_check):
        p.error('--guard-pi-timing is available for a Raspberry Pi run')
    if args.guard_nano_timing and (not is_nano or not is_run or args.host_check):
        p.error('--guard-nano-timing is available for an original Jetson Nano run')
    if args.guard_orin_timing and (not is_orin or not is_run or args.host_check):
        p.error('--guard-orin-timing is available for an AGX Orin run')
    if is_run and not args.host_check and not (args.guard_pi_timing or args.guard_nano_timing or args.guard_orin_timing):
        p.error('Use the appropriate board timing guard')
    if is_run and not args.host_check and (args.blocks, args.warmup, args.samples) != (4, 6, 12):
        p.error('The study uses four blocks, six warm-ups and 12 timed calls per path')
    if args.validation_limit and (not args.host_check or args.validation_limit < 1):
        p.error('The validation limit is only for host smoke tests')
    if args.qualification_timeout < 1:
        p.error('The qualification timeout must be positive')
    if args.exclude_pi_path and not args.guard_pi_timing:
        p.error('Only guarded Raspberry Pi timing supports path exclusions')
    paths = {m: args.models / f'{m}.onnx' for m in args.models_to_test}
    engine_paths = {}
    if args.engine_models:
        for engine in args.engines:
            for model, default in paths.items():
                candidate = args.engine_models / engine / default.name
                if candidate.is_file():
                    engine_paths[model, engine] = candidate
    with np.load(args.inputs, allow_pickle=False) as archive:
        bundle = {name: archive[name] for name in ('tensors', 'labels', 'images')}
    if args.validation_limit:
        bundle = {name: value[:args.validation_limit].copy() for name, value in bundle.items()}
    data = bundle['tensors']
    if (data.shape[1:] != (3, 224, 224) or data.dtype != np.float32 or not len(data) or
            not np.isfinite(data).all() or len(bundle['labels']) != len(data) or len(bundle['images']) != len(data)
            or np.any(bundle['labels'] < 0) or np.any(bundle['labels'] >= 1000)):
        p.error('Input bundle is incompatible')
    if not args.host_check and len(data) < 300:
        p.error('The board protocol requires at least 300 labeled validation images')
    versions = {}
    for name in ('numpy', 'onnx', *[ENGINE_PACKAGES[engine] for engine in args.engines]):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    converted = args.models.parent / 'converted'
    identity = dict(board=board, machine=platform.machine(), platform=platform.platform(),
                    processor=platform.processor(), core_ids=cpus, host_check=args.host_check,
                    versions=versions, python=platform.python_version(), engines=list(args.engines),
                    inputs=digest(args.inputs), models={m: digest(path) for m, path in paths.items()},
                    converted_models={item.relative_to(converted).as_posix(): digest(item)
                                      for item in sorted(converted.glob('*/*'))
                                      if item.stem in paths and item.parent.name in args.engines
                                      and item.suffix in {'.mnn', '.param', '.bin', '.tflite', '.pt', '.pte', '.tmfile', '.nb'}},
                    gate=GATE)
    native = {engine: digest(Path(os.environ[name])) for engine, name in NATIVE_LIBRARY.items()
              if engine in args.engines and os.environ.get(name) and Path(os.environ[name]).is_file()}
    if native:
        identity['native_runtime_sha256'] = native
    if engine_paths:
        identity['engine_models'] = {f'{engine}/{model}': digest(graph)
                                     for (model, engine), graph in sorted(engine_paths.items())}
    directory = args.output.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    metadata = dict(identity=identity, command=args.command, setup=args.setup, session=args.session,
                    seed=args.seed, blocks=args.blocks, warmup=args.warmup, samples=args.samples,
                    utc=datetime.now(timezone.utc).isoformat(),
                    boot_id=read_setting('/proc/sys/kernel/random/boot_id'),
                    cpu_governors={cpu: read_setting(f'/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_governor')
                                   for cpu in cpus},
                    cpu_max_khz={cpu: read_setting(f'/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_max_freq')
                                 for cpu in cpus})
    if shutil.which('vcgencmd'):
        status = subprocess.run(['vcgencmd', 'get_throttled'], capture_output=True, text=True)
        metadata['pi_throttling'] = status.stdout.strip() or status.stderr.strip()
    dump(directory / 'environment.json', metadata)
    if tuple(args.threads_to_test) != THREADS:
        metadata['threads_to_test'] = sorted(set(args.threads_to_test))
        dump(directory / 'environment.json', metadata)
    if args.command == 'check':
        if args.qualification_timeout != 1800:
            metadata['qualification_worker_timeout_seconds'] = args.qualification_timeout
            dump(directory / 'environment.json', metadata)
        del data
        dump(directory / 'qualification.json', check(bundle, paths, cpus, directory, args.engines,
                                                   engine_paths, sorted(set(args.threads_to_test)),
                                                   args.qualification_timeout))
    elif is_run:
        prior = json.loads((args.preflight / 'environment.json').read_text(encoding='utf-8'))
        complete = json.loads((args.preflight / 'complete.json').read_text(encoding='utf-8'))
        if complete['command'] != 'check' or prior['command'] != 'check' or prior['identity'] != identity:
            raise ValueError('Preflight must match runtime versions, checksums, board and affinity')
        qualification = args.preflight / 'qualification.json'
        cases = {(r['model'], r['engine'], r['threads']) for r in
                 json.loads(qualification.read_text(encoding='utf-8'))
                 if r['passed'] and r['threads'] in args.threads_to_test}
        if args.exclude_pi_path:
            allowed = {f'{model}:{engine}:{threads}': (model, engine, threads)
                       for model, engine, threads in cases}
            if not set(args.exclude_pi_path) <= allowed.keys():
                raise ValueError('A timing exclusion does not match a qualified path')
            cases.difference_update(allowed[path] for path in args.exclude_pi_path)
            metadata['excluded_pi_paths'] = sorted(set(args.exclude_pi_path))
        metadata['qualification_sha256'] = digest(qualification)
        if args.guard_pi_timing:
            metadata['pi_timing_guard_sha256'] = digest(Path(__file__).with_name('rpi_timing_health.py'))
        if args.guard_nano_timing:
            metadata['nano_timing_guard_sha256'] = digest(Path(__file__).with_name('jetson_timing_health.py'))
        if args.guard_orin_timing:
            metadata['orin_timing_guard_sha256'] = digest(Path(__file__).with_name('orin_timing_health.py'))
        dump(directory / 'environment.json', metadata)
        timing_inputs = data[:12, None].copy()
        del data, bundle
        timing(directory, paths, timing_inputs, cases, cpus, args, engine_paths)
    else:
        profile(directory, paths[args.model], data[:12, None], cpus, args)
    dump(directory / 'complete.json', dict(command=args.command))


if __name__ == '__main__':
    if sys.argv[1:] == ['_worker']:
        worker()
    else:
        main()
