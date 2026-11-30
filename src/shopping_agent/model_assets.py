"""Inspect model files without importing torch, loading tensors or downloading."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import zipfile

ROOT=Path(__file__).resolve().parents[2]


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def inspect(entry,path,purpose='export',crc=False):
    required=list((entry.get('known_file_sha256') or {}).keys())
    if entry['format']=='merged_inference_model':
        if purpose=='resume':raise ValueError('SFT300 is a merged inference model, not a full SFT training checkpoint')
    else:
        step=re.search(r'(500|650|800)$',entry['endpoint']).group(1)
        if path.name!='global_step_'+step:raise ValueError('Checkpoint directory does not match endpoint step')
        if purpose=='inference':raise ValueError('Export this global_step checkpoint before starting a model service')
        required+=['actor/model_world_size_1_rank_0.pt','actor/fsdp_config.json','actor/lora_train_meta.json','actor/huggingface/config.json']
        if purpose=='resume':required+=['actor/optim_world_size_1_rank_0.pt','actor/extra_state_world_size_1_rank_0.pt','data.pt']
    missing=[name for name in sorted(set(required)) if not (path/name).is_file() or (path/name).stat().st_size==0]
    if missing:return {'status':'failed','endpoint':entry['endpoint'],'missing':missing}
    for name,expected in (entry.get('known_file_sha256') or {}).items():
        if digest(path/name)!=expected:raise ValueError('Known file SHA256 mismatch: '+name)
    if entry['format']=='verl_global_step_checkpoint':
        meta=json.loads((path/'actor/lora_train_meta.json').read_text(encoding='utf-8'))
        config=json.loads((path/'actor/fsdp_config.json').read_text(encoding='utf-8'))
        if int(config['world_size'])!=1 or int(meta['r'])!=16 or int(meta['lora_alpha'])!=32:raise ValueError('Expected historical world_size1 / LoRA16 / alpha32')
        for name in required:
            if name.endswith('.pt'):
                with zipfile.ZipFile(path/name) as z:
                    if not z.namelist() or (crc and z.testzip() is not None):raise ValueError('Invalid checkpoint ZIP/CRC: '+name)
    return {'status':'passed','endpoint':entry['endpoint'],'purpose':purpose,'known_hashes_checked':len(entry.get('known_file_sha256') or {}),
            'identity_scope':'only the supplied historical file fingerprints; absent hashes are not inferred',
            'tensor_load_or_inference_performed':False,'public_weight_download_available':entry.get('download_url') is not None}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--list',action='store_true');p.add_argument('--endpoint');p.add_argument('--path',type=Path)
    p.add_argument('--purpose',choices=['inference','export','resume'],default='export');p.add_argument('--crc',action='store_true');a=p.parse_args()
    catalog=json.loads((ROOT/'assets/models.json').read_text(encoding='utf-8'))
    if a.list:
        print(json.dumps([{'endpoint':m['endpoint'],'availability':m['availability'],'local_path':m['expected_local_path']} for m in catalog['endpoints']],ensure_ascii=False,indent=2));return
    if not a.endpoint or a.path is None:p.error('Use --list, or specify --endpoint and --path')
    entry=next((m for m in catalog['endpoints'] if m['endpoint']==a.endpoint),None)
    if entry is None:p.error('Unknown endpoint')
    result=inspect(entry,a.path.resolve(),a.purpose,a.crc)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    if result['status']!='passed':raise SystemExit(1)


if __name__=='__main__':main()
