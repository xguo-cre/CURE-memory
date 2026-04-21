import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


DATASET_PRESETS = {
    'mimic': {
        'image_root': '/data/processed/MIMIC-CXR-VQA-eval/images',
        'metadata_path': '/data/processed/MIMIC-CXR-VQA-eval/metadata.json',
        'slug': 'MIMIC-CXR-VQA-eval',
    },
    'medxpert': {
        'image_root': '/data/processed/MedXpertQA-CXR/images',
        'metadata_path': '/data/processed/MedXpertQA-CXR/metadata.json',
        'slug': 'MedXpertQA-CXR',
    },
     'medxpert_rad': {
        'image_root': '/data/processed/MedXpert_radiology/images',
        'metadata_path': '/data/processed/MedXpert_radiology/metadata.json',
        'slug': 'MedXpert_radiology',
    },
    'omni': {
        'image_root': '/data/processed/OmniMedVQA-CXR-300/images',
        'metadata_path': '/data/processed/OmniMedVQA-CXR-300/metadata.json',
        'slug': 'OmniMedVQA-CXR-300',
    },
    'slake': {
        'image_root': '/data/processed/SLAKE-CXR-test/images',
        'metadata_path': '/data/processed/SLAKE-CXR-test/metadata.json',
        'slug': 'SLAKE-CXR-test',
    },
}


def parse_args():
    parser = argparse.ArgumentParser(
        description='Run the first N cases of three datasets with and without memory.'
    )
    parser.add_argument('--limit', type=int, default=80, help='Number of cases to keep from each dataset.')
    parser.add_argument(
        '--datasets',
        nargs='+',
        choices=sorted(DATASET_PRESETS.keys()),
        default=['mimic', 'medxpert', 'omni', 'slake'],
        help='Dataset presets to run. Defaults to all four.',
    )
    parser.add_argument(
        '--modes',
        nargs='+',
        choices=['memory', 'no-memory'],
        default=['no-memory', 'memory'],
        help='Run only selected modes. Defaults to both no-memory and memory.',
    )
    parser.add_argument(
        '--output_root',
        type=str,
        default='batch_runs/outputs',
        help='Directory for generated output JSON/JSONL files.',
    )
    parser.add_argument(
        '--log_root',
        type=str,
        default='batch_runs/log',
        help='Directory for generated logs.',
    )
    parser.add_argument(
        '--subset_root',
        type=str,
        default='batch_runs/subsets',
        help='Directory for generated first-N metadata files.',
    )
    parser.add_argument(
        '--runner_log_root',
        type=str,
        default='batch_runs/runner_logs',
        help='Directory for batch-runner stdout/stderr logs.',
    )
    parser.add_argument(
        '--run_name',
        type=str,
        default=None,
        help='Optional run-name prefix under output_root/log_root. Defaults to the LRM model basename if provided.',
    )
    parser.add_argument(
        '--python_executable',
        type=str,
        default=sys.executable,
        help='Python interpreter used to launch main.py subprocesses. Defaults to the current interpreter.',
    )
    parser.add_argument(
        '--cuda_visible_devices',
        type=str,
        default=None,
        help=(
            'Explicit CUDA_VISIBLE_DEVICES value for subprocesses, e.g. "0,1". '
            'When omitted, the runner preserves the current environment if present; '
            'otherwise main.py may fall back to its own default.'
        ),
    )
    parser.add_argument(
        '--overwrite',
        action='store_true',
        help='Remove existing outputs/logs for a run before rerunning it.',
    )
    parser.add_argument(
        '--dry_run',
        action='store_true',
        help='Print commands without executing them.',
    )
    parser.add_argument(
        '--retry_gpu_memory_utilization',
        type=float,
        nargs='*',
        default=[0.80, 0.75, 0.70, 0.65],
        help='Fallback gpu_memory_utilization values to retry when vLLM fails to start due to insufficient free GPU memory.',
    )
    parser.add_argument(
        '--retry_wait_seconds',
        type=float,
        default=8.0,
        help='Seconds to wait before retrying after a failed subprocess start.',
    )
    parser.add_argument(
        '--sleep_between_runs',
        type=float,
        default=5.0,
        help='Seconds to wait between successful batch commands so GPU resources can settle.',
    )
    parser.add_argument(
        '--continue_on_error',
        dest='continue_on_error',
        action='store_true',
        help='Continue remaining runs even if one command fails. Enabled by default.',
    )
    parser.add_argument(
        '--fail_fast',
        dest='continue_on_error',
        action='store_false',
        help='Stop immediately when one command fails.',
    )
    parser.set_defaults(continue_on_error=True)
    args, passthrough = parser.parse_known_args()
    args.passthrough = passthrough
    return args


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def infer_run_name(passthrough: list[str], explicit_run_name: str | None) -> str:
    if explicit_run_name:
        return explicit_run_name
    for idx, token in enumerate(passthrough):
        if token == '--lrm_model_name' and idx + 1 < len(passthrough):
            return Path(passthrough[idx + 1]).name or 'custom-model'
    return 'default-model'


def ensure_subset(metadata_path: Path, subset_path: Path, limit: int):
    subset_path.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(metadata_path.read_text(encoding='utf-8'))
    if not isinstance(data, list):
        raise ValueError(f'Metadata at {metadata_path} is not a list.')
    subset = data[:limit]
    subset_path.write_text(json.dumps(subset, ensure_ascii=False, indent=2), encoding='utf-8')


def remove_if_exists(path: Path):
    if path.is_dir():
        shutil.rmtree(path)
    elif path.exists():
        path.unlink()


def build_command(
    *,
    python_executable: str,
    dataset_key: str,
    preset: dict,
    subset_path: Path,
    save_json_path: Path,
    log_dir: Path,
    with_memory: bool,
    passthrough: list[str],
    gpu_memory_utilization_override: float | None = None,
) -> list[str]:
    command = [
        python_executable,
        'main.py',
        '--image_root', preset['image_root'],
        '--metadata_path', str(subset_path),
        '--save_json', str(save_json_path),
        '--log_dir', str(log_dir),
    ]
    command.append('--memory' if with_memory else '--no-memory')
    command.extend(passthrough)
    if (
        '--safe-runtime' not in passthrough
        and '--no-safe-runtime' not in passthrough
    ):
        command.append('--safe-runtime')
    if gpu_memory_utilization_override is not None:
        command.extend(['--gpu_memory_utilization', str(gpu_memory_utilization_override)])
    return command


def runner_log_path(
    runner_log_root: Path,
    dataset_key: str,
    with_memory: bool,
    attempt_idx: int,
) -> Path:
    mode_name = 'memory' if with_memory else 'no-memory'
    timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    return runner_log_root / f'{dataset_key}_{mode_name}_attempt{attempt_idx}_{timestamp}.log'


def passthrough_has_option(passthrough: list[str], option_name: str) -> bool:
    return option_name in passthrough


def passthrough_option_value(passthrough: list[str], option_name: str) -> str | None:
    for idx, token in enumerate(passthrough):
        if token == option_name and idx + 1 < len(passthrough):
            return passthrough[idx + 1]
    return None


def log_contains_gpu_memory_error(log_path: Path) -> bool:
    if not log_path.exists():
        return False
    text = log_path.read_text(encoding='utf-8', errors='replace')
    return (
        'desired GPU memory utilization' in text
        or 'Free memory on device cuda:0' in text
        or 'Engine core initialization failed' in text and 'gpu_memory_utilization' in text
    )


def run_one_command(
    command: list[str],
    cwd: Path,
    dry_run: bool,
    log_path: Path,
    env: dict[str, str] | None,
):
    command_text = ' '.join(command)
    print(command_text, flush=True)
    if dry_run:
        return
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open('w', encoding='utf-8') as log_file:
        log_file.write(f'Command: {command_text}\n')
        log_file.write(f'Working directory: {cwd}\n\n')
        if env is not None:
            log_file.write(f"CUDA_VISIBLE_DEVICES={env.get('CUDA_VISIBLE_DEVICES', '<unset>')}\n\n")
        log_file.flush()
        try:
            subprocess.run(
                command,
                cwd=cwd,
                check=True,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                text=True,
                env=env,
            )
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(
                f'Command failed with exit code {exc.returncode}. '
                f'Runner log: {log_path}'
            ) from exc


def resolve_retry_gpu_utils(
    retry_gpu_memory_utilization: list[float],
    initial_gpu_memory_utilization: float | None,
) -> list[float]:
    resolved: list[float] = []
    seen: set[float] = set()
    for value in retry_gpu_memory_utilization:
        rounded = round(float(value), 4)
        if initial_gpu_memory_utilization is not None and abs(rounded - initial_gpu_memory_utilization) < 1e-6:
            continue
        if rounded in seen:
            continue
        seen.add(rounded)
        resolved.append(rounded)
    return resolved


def run_with_retries(
    *,
    command_builder_kwargs: dict,
    cwd: Path,
    dry_run: bool,
    runner_log_root: Path,
    dataset_key: str,
    with_memory: bool,
    retry_gpu_memory_utilization: list[float],
    allow_gpu_retry: bool,
    retry_wait_seconds: float,
    env: dict[str, str] | None,
):
    attempts: list[float | None] = [None]
    if allow_gpu_retry:
        attempts.extend(retry_gpu_memory_utilization)

    last_error: RuntimeError | None = None
    for attempt_idx, gpu_util in enumerate(attempts, start=1):
        command = build_command(
            **command_builder_kwargs,
            gpu_memory_utilization_override=gpu_util,
        )
        log_path = runner_log_path(
            runner_log_root=runner_log_root,
            dataset_key=dataset_key,
            with_memory=with_memory,
            attempt_idx=attempt_idx,
        )
        try:
            run_one_command(
                command,
                cwd=cwd,
                dry_run=dry_run,
                log_path=log_path,
                env=env,
            )
            return
        except RuntimeError as exc:
            last_error = exc
            if dry_run:
                raise
            should_retry = (
                allow_gpu_retry
                and gpu_util is None
                and log_contains_gpu_memory_error(log_path)
            )
            if should_retry:
                print(
                    f'GPU memory startup failure detected for {dataset_key} '
                    f'({"memory" if with_memory else "no-memory"}). '
                    f'Retrying with lower --gpu_memory_utilization values...',
                    flush=True,
                )
                if retry_wait_seconds > 0:
                    time.sleep(retry_wait_seconds)
                continue
            if gpu_util is not None and attempt_idx < len(attempts):
                if retry_wait_seconds > 0:
                    time.sleep(retry_wait_seconds)
                continue
            raise

    if last_error is not None:
        raise last_error


def main():
    args = parse_args()
    root = repo_root()
    run_name = infer_run_name(args.passthrough, args.run_name)

    output_root = root / args.output_root / run_name
    log_root = root / args.log_root / run_name
    subset_root = root / args.subset_root / run_name
    runner_log_root = root / args.runner_log_root / run_name

    output_root.mkdir(parents=True, exist_ok=True)
    log_root.mkdir(parents=True, exist_ok=True)
    subset_root.mkdir(parents=True, exist_ok=True)
    runner_log_root.mkdir(parents=True, exist_ok=True)

    failures: list[str] = []
    explicit_gpu_util = passthrough_option_value(args.passthrough, '--gpu_memory_utilization')
    initial_gpu_util = float(explicit_gpu_util) if explicit_gpu_util is not None else None
    retry_gpu_utils = resolve_retry_gpu_utils(
        args.retry_gpu_memory_utilization,
        initial_gpu_util,
    )
    child_env = os.environ.copy()
    if args.cuda_visible_devices is not None:
        child_env['CUDA_VISIBLE_DEVICES'] = args.cuda_visible_devices

    for dataset_key in args.datasets:
        preset = DATASET_PRESETS[dataset_key]
        metadata_path = Path(preset['metadata_path'])
        if not metadata_path.exists():
            raise FileNotFoundError(f'Metadata not found: {metadata_path}')

        subset_path = subset_root / f'{dataset_key}_first{args.limit}.json'
        ensure_subset(metadata_path, subset_path, args.limit)

        for mode_name in args.modes:
            with_memory = mode_name == 'memory'
            save_json_path = output_root / f'{dataset_key}_{mode_name}_first{args.limit}.json'
            log_dir = log_root / mode_name / preset['slug']

            if args.overwrite:
                remove_if_exists(save_json_path)
                remove_if_exists(Path(str(save_json_path) + 'l'))
                remove_if_exists(log_dir)

            if save_json_path.exists() and not args.overwrite:
                print(f'Skip existing output: {save_json_path}')
                continue

            command_builder_kwargs = dict(
                python_executable=args.python_executable,
                dataset_key=dataset_key,
                preset=preset,
                subset_path=subset_path,
                save_json_path=save_json_path,
                log_dir=log_dir,
                with_memory=with_memory,
                passthrough=args.passthrough,
            )
            try:
                run_with_retries(
                    command_builder_kwargs=command_builder_kwargs,
                    cwd=root,
                    dry_run=args.dry_run,
                    runner_log_root=runner_log_root,
                    dataset_key=dataset_key,
                    with_memory=with_memory,
                    retry_gpu_memory_utilization=retry_gpu_utils,
                    allow_gpu_retry=not passthrough_has_option(args.passthrough, '--gpu_memory_utilization'),
                    retry_wait_seconds=args.retry_wait_seconds,
                    env=child_env,
                )
                if not args.dry_run and args.sleep_between_runs > 0:
                    time.sleep(args.sleep_between_runs)
            except RuntimeError as exc:
                print(str(exc), file=sys.stderr, flush=True)
                failures.append(str(exc))
                if not args.continue_on_error:
                    raise

    if failures:
        raise SystemExit(
            'Batch run finished with failures:\n' + '\n'.join(failures)
        )


if __name__ == '__main__':
    main()
