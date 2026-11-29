"""Print a read-only AutoDL asset inventory. No GPU, model loading or transfers.

Run on AutoDL:
python tools/inspect_cloud_delivery_assets.py --parent /root/autodl-tmp/work/my_shopping_agent
Redirect stdout to a JSON file if desired. File sizes are not checksum validation.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def git(folder, *args):
    if not (folder / '.git').exists():
        return None
    env = os.environ.copy(); env['GIT_OPTIONAL_LOCKS'] = '0'
    p = subprocess.run(['git', '-c', 'core.quotepath=false', *args], cwd=folder, capture_output=True, text=True, env=env)
    return {'returncode': p.returncode, 'stdout': p.stdout.strip(), 'stderr': p.stderr[:300]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--parent', type=Path, required=True)
    ap.add_argument('--extra-root', type=Path, action='append', default=[], help='Additional known model directory; read-only scan.')
    args = ap.parse_args()
    parent = args.parent.resolve()
    roots = [parent / 'outputs/runs', parent / 'upstream/shopping-grpo-longhorizon/outputs/runs', parent / 'outputs/models', parent / 'upstream/shopping-grpo-longhorizon/outputs/models'] + args.extra_root
    hf = Path(os.environ.get('HF_HUB_CACHE') or (Path(os.environ.get('HF_HOME', str(Path.home() / '.cache/huggingface'))) / 'hub'))
    dirs, files, scan_errors = [], [], []
    skip = {'.git', '__pycache__', 'node_modules', 'site-packages'}
    wanted = {'.safetensors', '.pt', '.pth', '.bin', '.ckpt', '.distcp'}
    names = {'config.json', 'adapter_config.json', 'generation_config.json', 'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json', 'model.safetensors.index.json', 'pytorch_model.bin.index.json', 'latest_checkpointed_iteration.txt', 'uv.lock', 'pyproject.toml', 'pip_freeze.txt', 'package_versions.json'}
    for root in roots:
        if not root.exists():
            continue
        for folder, subdirs, entries in os.walk(root, onerror=lambda e: scan_errors.append(str(e))):
            subdirs[:] = [d for d in subdirs if d not in skip and not d.startswith('.venv')]
            p = Path(folder)
            if p.name.startswith('global_step_') or p.name in {'merged', 'sft-merged', 'sft-lora', 'actor', 'runtime'}:
                dirs.append(str(p))
            for name in entries:
                if name.startswith('.env'):
                    continue
                f = p / name
                if f.suffix.lower() in wanted or name in names or any(x in name.lower() for x in ['optimizer', 'scheduler', 'rng_state', 'extra_state']):
                    try:
                        files.append({'path': str(f), 'bytes': f.stat().st_size, 'symlink': f.is_symlink()})
                    except OSError as exc:
                        scan_errors.append(str(exc))
    cache_models = [str(p) for p in hf.glob('models--*')] if hf.exists() else []
    runtime = parent / 'upstream/shopping-grpo-longhorizon/outputs/bounded_resume500_to650/runtime'
    roots_info = [{'path': str(p), 'exists': p.exists()} for p in roots + [hf, runtime]]
    payload = {'scope': 'Current read-only file inventory; no checksum certification, model loading, GPU calls, training, replay, upload, deletion or credential reads.', 'python': sys.version, 'parent': str(parent), 'roots': roots_info, 'candidate_model_checkpoint_runtime_dirs': sorted(set(dirs)), 'candidate_files': files, 'HF_cache_model_directories': cache_models, 'filesystem_free_bytes': shutil.disk_usage(parent).free if parent.exists() else None, 'git_parent_head': git(parent, 'rev-parse', 'HEAD'), 'git_parent_status': git(parent, 'status', '--short'), 'git_upstream_head': git(parent / 'upstream/shopping-grpo-longhorizon', 'rev-parse', 'HEAD'), 'git_upstream_status': git(parent / 'upstream/shopping-grpo-longhorizon', 'status', '--short'), 'scan_errors': scan_errors}
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
