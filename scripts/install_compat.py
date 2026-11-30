"""Apply the eight captured compatibility files to this delivery's GPU venv only."""
import hashlib
import importlib.metadata as meta
import json
from pathlib import Path
import sys


def main():
    root=Path(__file__).resolve().parents[1];env=root/'.venv-gpu'
    if Path(sys.prefix).resolve()!=env.resolve():raise RuntimeError('Run only with this delivery .venv-gpu Python')
    recipe=json.loads((root/'provenance/selected_recipe.json').read_text(encoding='utf-8'))
    for name,info in recipe['gpu_environment']['package_checks'].items():
        if meta.version(name).split('+')[0]!=info['locked']:raise RuntimeError('GPU package version mismatch: '+name)
    direct=json.loads(meta.distribution('transformers').read_text('direct_url.json') or '{}')
    if direct.get('vcs_info',{}).get('commit_id')!=recipe['gpu_environment']['transformers_commit']:raise RuntimeError('Transformers revision mismatch')
    entries=[]
    for source in sorted((root/'patches/installed_sources').rglob('*.py')):
        rel=source.relative_to(root/'patches/installed_sources');target=Path(meta.distribution(rel.parts[0]).locate_file(rel)).resolve()
        if not target.is_relative_to(env.resolve()) or not target.is_file():raise RuntimeError('Unexpected installed module target')
        entries.append((source,rel,target))
    if len(entries)!=8:raise RuntimeError('Expected8 compatibility files')
    changes=[]
    for source,rel,target in entries:
        old=target.read_bytes();new=source.read_bytes();before=hashlib.sha256(old).hexdigest();after=hashlib.sha256(new).hexdigest()
        backup=root/'outputs/install/compat_backup'/rel
        if old!=new:
            backup.parent.mkdir(parents=True,exist_ok=True)
            if not backup.exists():backup.write_bytes(old)
            target.write_bytes(new)
        if hashlib.sha256(target.read_bytes()).hexdigest()!=after:raise RuntimeError('Compatibility write failed')
        changes.append({'path':str(rel),'before':before,'after':after})
    out=root/'outputs/install/compatibility.json';out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(changes,indent=2)+'\n',encoding='utf-8')
    print('Verified8 historical compatibility modules in isolated GPU environment.')


if __name__=='__main__':main()
