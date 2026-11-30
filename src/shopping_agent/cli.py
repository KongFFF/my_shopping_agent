"""Portable, standard-library delivery verification and offline reproduction."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''): h.update(block)
    return h.hexdigest()


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def verify():
    m = load(ROOT / 'provenance/build_manifest.json')
    for entry in m['files']:
        path = ROOT / entry['path']
        if not path.is_file() or path.stat().st_size != entry['bytes'] or digest(path) != entry['sha256']:
            raise RuntimeError('Delivery file mismatch: ' + entry['path'])
    archive = ROOT / 'evidence/research_inputs.zip'
    with zipfile.ZipFile(archive) as z:
        expected = m['research_inputs']
        if set(z.namelist()) != {e['member'] for e in expected}:
            raise RuntimeError('Research input member list mismatch')
        for e in expected:
            data = z.read(e['member'])
            if len(data) != e['bytes'] or hashlib.sha256(data).hexdigest() != e['sha256']:
                raise RuntimeError('Research input mismatch: ' + e['member'])
    return {'status': 'passed', 'delivery_files': len(m['files']), 'research_inputs': len(m['research_inputs'])}


def results(output):
    human = load(ROOT / 'evidence/results/human_final_endpoints.json')
    endpoints = human['endpoints']
    rows = []
    for name, item in endpoints.items():
        n = item['n']
        if n != 200 or not 0 <= item['strict'] <= item['native'] <= n:
            raise RuntimeError('Invalid human endpoint denominator')
        rows.append({'endpoint': name, **item, 'strict_percent': item['strict'] * 100 / n,
                     'acceptable_percent': item['native'] * 100 / n})
    gain = endpoints['B800']['native'] - endpoints['A800']['native']
    report = {'rubric': human['rubric'], 'endpoints': rows, 'B800_vs_A800_acceptable_gain_pp': gain / 2,
              'meaning': 'Recomputed from frozen human totals; this does not regenerate human judgments.'}
    output.mkdir(parents=True, exist_ok=True)
    (output / 'human_results.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    table = ['|端点|严格成功|购买可接受|', '|---|---:|---:|']
    table += [f"|{r['endpoint']}|{r['strict']}/200 ({r['strict_percent']:.1f}%)|{r['native']}/200 ({r['acceptable_percent']:.1f}%)|" for r in rows]
    (output / 'human_results.md').write_text('\n'.join(table) + '\n', encoding='utf-8')
    return report


def studies(output, selected):
    if output.exists():
        raise RuntimeError('Choose a NEW study output directory; frozen evidence will not be overwritten')
    output.mkdir(parents=True)
    project = output / 'project'
    project.mkdir()
    with zipfile.ZipFile(ROOT / 'evidence/research_inputs.zip') as archive:
        for member in archive.infolist():
            target = (project / member.filename).resolve()
            if not target.is_relative_to(project.resolve()): raise RuntimeError('Unsafe archive path')
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.read(member))
    (project / 'tools').mkdir()
    mappings = [('semantic', 'fs_f_semantic_review_20261128', 'analyze_fs_f_semantic_review.py', 'revealed_results.json'),
                ('signals', 'failure_signal_types_20261128', 'analyze_failure_signal_types.py', 'results.json')]
    checks = []
    for key, folder, script, result in mappings:
        if selected not in ('all', key): continue
        destination = project / 'analysis' / folder
        shutil.copytree(ROOT / 'evidence/studies' / folder, destination)
        text = (ROOT / 'provenance/reproduce_sources' / script).read_text(encoding='utf-8')
        # Statistical outputs are reproduced without a platform-specific drawing stack.
        if key == 'signals':
            if text.count('    write_figures(stages)') != 1: raise RuntimeError('Unexpected frozen plotting call')
            text = text.replace('    write_figures(stages)', '    # Figures are optional; numeric audit remains unchanged.')
        path = project / 'tools' / script
        path.write_text(text, encoding='utf-8', newline='\n')
        logfile = output / (key + '.log')
        with logfile.open('w', encoding='utf-8') as log:
            p = subprocess.run([sys.executable, '-X', 'utf8', str(path)], cwd=project, stdout=log, stderr=subprocess.STDOUT)
        if p.returncode: raise RuntimeError(f'{key} reproduction failed; inspect {logfile}')
        actual = load(destination / result)
        expected = load(ROOT / 'evidence/studies' / folder / result)
        if actual != expected: raise RuntimeError(key + ' scientific result differs from frozen reference')
        checks.append({'study': key, 'scientific_result_exact_match': True, 'result': str(destination / result)})
    report = {'status': 'passed', 'studies': checks, 'figure_generation': 'not run',
              'semantic_judgments': 'frozen inputs; not generated again'}
    (output / 'acceptance.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('verify')
    r = commands.add_parser('results')
    r.add_argument('--output', type=Path, default=ROOT / 'outputs/results')
    s = commands.add_parser('studies')
    s.add_argument('--study', choices=['all', 'semantic', 'signals'], default='all')
    s.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.command in ('results', 'studies'):
        target = args.output.resolve()
        protected = [ROOT / p for p in ['evidence', 'provenance', 'vendor', 'src', 'docs', 'assets', 'patches', 'scripts', 'tests', 'requirements']]
        if target == ROOT or any(target.is_relative_to(p) or p.is_relative_to(target) for p in protected):
            raise RuntimeError('Use an output directory outside frozen delivery inputs')
    if args.command == 'verify': report = verify()
    elif args.command == 'results': report = results(args.output.resolve())
    else:
        target = args.output.resolve()
        protected = [ROOT / p for p in ['evidence', 'provenance', 'vendor', 'src', 'docs', 'assets', 'patches']]
        if target == ROOT or any(target.is_relative_to(p) or p.is_relative_to(target) for p in protected):
            raise RuntimeError('Use an output directory outside frozen delivery inputs')
        verify()
        report = studies(target, args.study)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__': main()
