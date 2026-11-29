"""Export delivery source/environment evidence only; standard library, no ML imports.

Reads project/runtime source, selected run receipts and package metadata. Excludes
models, datasets, caches, virtualenv trees and credential files. Writes a new
ZIP/manifest/README under --output-dir. Does not invoke Git mutations or uploads.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import zipfile

EXTENSIONS = {'.py', '.sh', '.yaml', '.yml', '.toml', '.lock', '.json', '.md', '.patch', '.txt', '.html', '.css', '.js', '.jinja', '.j2'}
SKIP = {'.git', '__pycache__', 'node_modules', 'site-packages', 'data', 'models', 'checkpoints', 'logs', 'wandb', 'swanlog', '.ipynb_checkpoints'}
COMPAT = ['verl/trainer/ppo/ray_trainer.py', 'verl/trainer/ppo/core_algos.py', 'verl/workers/utils/losses.py', 'verl/utils/torch_functional.py', 'verl/workers/engine/fsdp/transformer_impl.py', 'verl/utils/checkpoint/fsdp_checkpoint_manager.py', 'verl/model_merger/fsdp_model_merger.py', 'peft/peft_model.py']
SAFE_VALUES = {'none', 'null', 'false', 'true', 'str', 'string', 'optional[str]', 'redacted', '[redacted]'}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def sensitive(raw):
    # Omit whole suspect files and report only the path, never matched values.
    text = raw.decode('utf-8', errors='replace')
    if re.search(r'-----BEGIN (?:OPENSSH |RSA |EC |DSA )?PRIVATE KEY-----', text):
        return True
    if re.search(r'https?://[^\s/"\']+:[^\s/@"\']+@', text):
        return True
    if re.search(r'\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9_-]{20,}|AKIA[0-9A-Z]{16})\b', text):
        return True
    pattern = r'(?im)\b[\w.-]*(?:api[_-]?key|password|access[_-]?token|secret(?:[_-]?key)?|authorization|github[_-]?token|hf[_-]?token)\b["\']?\s*[:=]\s*["\']?([^\s"\'#,}\]]+)'
    for match in re.finditer(pattern, text):
        value = match.group(1).lower()
        if value in SAFE_VALUES or value.startswith(('$', 'os.', 'args.', 'self.', 'cfg.', 'config.', 'getenv', 'environ', '<', '{', 'secrets.', 'secret.')):
            continue
        return True
    return False


def execute(args, cwd=None, timeout=25):
    env = os.environ.copy(); env['GIT_OPTIONAL_LOCKS'] = '0'
    try:
        p = subprocess.run(args, cwd=cwd, env=env, capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=timeout)
        return {'returncode': p.returncode, 'stdout': p.stdout, 'stderr': p.stderr[:1200]}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {'returncode': 'unavailable', 'stdout': '', 'stderr': type(exc).__name__}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    parent, dest = args.parent.resolve(), args.output_dir.resolve()
    if not parent.is_dir() or dest.exists() or dest == parent or parent.is_relative_to(dest):
        raise ValueError('Existing project and a NEW output directory required; nothing overwritten.')
    dest.mkdir(parents=True)
    payload, entries, skipped, missing, projects = {}, [], [], [], []
    seen_files, seen_projects = set(), set()

    def add_bytes(member, raw, origin=None):
        if len(raw) > 12 * 1024 * 1024:
            skipped.append({'source': origin or member, 'reason': 'text_file_size_limit'}); return
        if sensitive(raw):
            skipped.append({'source': origin or member, 'reason': 'credential_like_content; bytes_not_exported'}); return
        payload[member] = raw
        entries.append({'member': member, 'source': origin, 'bytes': len(raw), 'sha256': sha(raw)})

    def add_file(p, member):
        if p.is_symlink():
            skipped.append({'source': str(p), 'reason': 'symlink_not_followed'}); return
        if not p.is_file():
            missing.append(str(p)); return
        if p.name.startswith(('.env', 'id_rsa', 'id_ed25519')) or p.name.lower() in {'credentials', 'credentials.json', '.netrc', 'token.json'} or p.suffix in {'.pem', '.key'}:
            skipped.append({'source': str(p), 'reason': 'credential_filename'}); return
        key = str(p.resolve())
        if key in seen_files:
            return
        seen_files.add(key)
        if p.stat().st_size > 12 * 1024 * 1024:
            skipped.append({'source': str(p), 'reason': 'file_size_limit'}); return
        add_bytes(member, p.read_bytes(), str(p))

    def tree(folder, prefix):
        if not folder.is_dir():
            return
        for current, dirs, names in os.walk(folder):
            dirs[:] = [d for d in dirs if d not in SKIP and not d.startswith('.venv')]
            for name in sorted(names):
                p = Path(current) / name
                if p.suffix.lower() in EXTENSIONS or name in {'LICENSE', 'NOTICE', 'AGENTS.md'}:
                    add_file(p, prefix + '/' + p.relative_to(folder).as_posix())

    def project(folder, role):
        folder = folder.resolve()
        if not folder.is_relative_to(parent):
            skipped.append({'source': str(folder), 'reason': 'project_outside_parent'}); return
        if not folder.is_dir():
            missing.append(str(folder)); return
        if str(folder) in seen_projects:
            return
        seen_projects.add(str(folder))
        prefix = 'projects/' + f'{len(projects):02d}_{role}'
        projects.append({'role': role, 'path': str(folder), 'archive_prefix': prefix})
        for name in ['src', 'scripts', 'configs', 'patches', 'tools', 'environments']:
            tree(folder / name, prefix + '/' + name)
        for p in sorted((folder / 'experiments').glob('group_weight*')) if (folder / 'experiments').exists() else []:
            tree(p, prefix + '/experiments/' + p.name)
        for name in ['pyproject.toml', 'uv.lock', 'README.md', 'AGENTS.md', '.gitmodules', '.gitattributes', 'LICENSE', 'NOTICE']:
            p = folder / name
            if p.is_file():
                add_file(p, prefix + '/' + name)
        for p in (folder / 'data').glob('**/metadata.json') if (folder / 'data').exists() else []:
            add_file(p, prefix + '/' + p.relative_to(folder).as_posix())
        p = folder / 'data/environment.json'
        if p.is_file():
            add_file(p, prefix + '/data/environment.json')
        if (folder / '.git').exists():
            for label, argv in [('head', ['rev-parse', 'HEAD']), ('status', ['status', '--porcelain=v1', '-uall']), ('tracked_names', ['ls-files'])]:
                result = execute(['git', '-c', 'core.quotepath=false', *argv], cwd=folder)
                add_bytes(prefix + '/git_' + label + '.json', json.dumps(result, ensure_ascii=False, indent=2).encode())
            result = execute(['git', 'diff', '--no-ext-diff', '--no-color', 'HEAD', '--', 'src', 'scripts', 'configs', 'patches', 'tools', 'pyproject.toml', 'uv.lock'], cwd=folder)
            add_bytes(prefix + '/tracked_changes.patch', result['stdout'].encode())

    project(parent, 'parent')
    upstream = parent / 'upstream/shopping-grpo-longhorizon'
    project(upstream, 'upstream')
    project(upstream / 'outputs/bounded_resume500_to650/runtime', 'training_runtime')
    # Discover per-run code checkouts from receipts; export selected fields only.
    run_roots = [parent / 'outputs/runs', upstream / 'outputs/runs']
    receipt_fields = ['version', 'experiment', 'gamma', 'project', 'runtime', 'repo', 'output', 'protocol_sha256', 'implementation_manifest_sha256', 'config_hashes', 'resume_step', 'target_step', 'source_checkpoint', 'source_model_sha256']
    for root in run_roots:
        if not root.is_dir():
            continue
        for run in sorted(root.iterdir()):
            if not run.is_dir() or not re.match(r'(?:[bc](?:500|650|800)|grpo_baseline|sft_)', run.name):
                continue
            prefix = 'runs/' + ('parent_' if root == run_roots[0] else 'upstream_') + run.name
            for rp in sorted(run.glob('*run.json')):
                try:
                    data = json.loads(rp.read_text(encoding='utf-8'))
                except (OSError, ValueError):
                    continue
                safe = {k: data[k] for k in receipt_fields if k in data}
                add_bytes(prefix + '/' + rp.name, json.dumps(safe, ensure_ascii=False, indent=2).encode(), str(rp) + ' [selected_fields_only]')
                for k in ['repo', 'runtime']:
                    if isinstance(data.get(k), str):
                        project(Path(data[k]), 'run_' + k)
            tree(run / 'configs', prefix + '/configs')
            # These locations include original SFT/GRPO dependency snapshots.
            prep = run / 'preparation'
            if prep.is_dir():
                for current, dirs, names in os.walk(prep):
                    dirs[:] = [d for d in dirs if not d.startswith('.venv') and d not in SKIP]
                    if Path(current).name == 'snapshot':
                        tree(Path(current), prefix + '/preparation/' + Path(current).relative_to(prep).as_posix())
                        dirs[:] = []
    # Package metadata query imports no torch/transformers/verl modules.
    py_candidates = [Path(sys.executable), upstream / '.venv/bin/python', upstream / '.venv-shop/bin/python', upstream / '.venv-shopsim/bin/python', parent / '.venv/bin/python']
    for base in [parent, upstream]:
        py_candidates.extend(sorted(base.glob('.venv*/bin/python')))
    for p in sorted(parent.glob('outputs/*/runtime/.venv/bin/python')):
        py_candidates.append(p)
    query = "import sys,json,sysconfig,importlib.metadata as m; print(json.dumps({'python':sys.version,'executable':sys.executable,'sites':sysconfig.get_paths(),'packages':sorted([{'name':d.metadata.get('Name',''),'version':d.version}for d in m.distributions()],key=lambda d:d['name'].lower())}))"
    checked_python = set()
    for executable in py_candidates:
        if not executable.is_file() or str(executable) in checked_python:
            continue
        checked_python.add(str(executable))
        result = execute([str(executable), '-c', query])
        label = f'environments/{len(checked_python):02d}'
        if result['returncode'] != 0:
            add_bytes(label + '/query_failed.json', json.dumps(result).encode()); continue
        try:
            info = json.loads(result['stdout'])
        except ValueError:
            missing.append(str(executable) + ': metadata query returned non-JSON'); continue
        add_bytes(label + '/packages.json', json.dumps(info, ensure_ascii=False, indent=2).encode())
        for site in sorted({info['sites'].get('purelib'), info['sites'].get('platlib')} - {None}):
            for relative in COMPAT:
                candidate = Path(site) / relative
                if candidate.is_file():
                    add_file(candidate, label + '/installed_source/' + relative)
    driver = Path('/proc/driver/nvidia/version')
    if driver.is_file():
        add_file(driver, 'system/nvidia_driver.txt')
    nvcc = shutil.which('nvcc')
    if nvcc:
        add_bytes('system/nvcc.json', json.dumps(execute([nvcc, '--version'])).encode())
    add_file(Path(__file__).resolve(), 'exporter/export_delivery_source_environment.py')
    archive = dest / 'source_environment.zip'
    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for member in sorted(payload):
            z.writestr(member, payload[member])
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None:
            raise RuntimeError('ZIP CRC failed; do not publish.')
    if archive.stat().st_size > 80 * 1024 * 1024:
        raise RuntimeError('Archive exceeds80MiB; inspect scope before Git publication.')
    manifest = {'schema': 'delivery-source-environment-v1', 'parent': str(parent), 'archive': archive.name, 'archive_bytes': archive.stat().st_size, 'archive_sha256': sha(archive.read_bytes()), 'files': entries, 'projects': projects, 'skipped': skipped, 'missing': sorted(set(missing)), 'scope': 'Source/config/package metadata only; no weights, datasets, virtualenv trees, inference, training or original workspace mutation. Configuration files with suspected literal credentials omitted. Missing items are findings, not silently recovered.'}
    (dest / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    (dest / 'README.md').write_text('# Source and environment evidence\n\nZIP and per-member SHA256 are in manifest.json. Check missing/skipped entries before declaring delivery complete. Run receipts contain selected provenance fields only; original credentials and env_vars are not exported. No model loading or training occurred.\n', encoding='utf-8')
    print(json.dumps({'output': str(dest), 'archive_bytes': archive.stat().st_size, 'files': len(entries), 'projects': len(projects), 'missing': len(set(missing)), 'skipped': len(skipped), 'archive_sha256': manifest['archive_sha256']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
