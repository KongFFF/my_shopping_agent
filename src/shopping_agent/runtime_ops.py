"""Portable installation and fixed-recipe execution plans. Planning is the default."""
import argparse
import copy
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import venv
import zipfile

ROOT = Path(__file__).resolve().parents[2]
VENDOR = ROOT / 'vendor/shopping-grpo'
GPU = ROOT / '.venv-gpu'
ENV = ROOT / '.venv-environment'


def load(path): return json.loads(path.read_text(encoding='utf-8'))
def python_at(path): return path / ('Scripts/python.exe' if sys.platform == 'win32' else 'bin/python')
def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()


def output_path(path):
    path = path.resolve()
    if path == ROOT or any(path.is_relative_to(ROOT/p) or (ROOT/p).is_relative_to(path) for p in ['vendor','evidence','provenance','src','docs','assets','patches','scripts','tests','requirements','configs']):
        raise ValueError('Output must be outside frozen delivery inputs')
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise ValueError('A new or empty output directory is required')
    return path


def environment(out, url):
    return {'PYTHONPATH': os.pathsep.join([str(ROOT/'src'), str(VENDOR/'src')]),
            'SHOPPING_GRPO_ROOT': str(VENDOR), 'SHOPPING_ENVIRONMENT_VERSION': 'shopsimulator-environment-v2.1',
            'SHOPPING_ENV_MANIFEST': str(VENDOR/'data/environment.json'), 'SHOPSIM_BASE_URL': url,
            'SHOPPING_AGENT_LOOP_CONFIG': str(VENDOR/'configs/agent_loop.yaml'),
            'SHOPPING_TOOL_CONFIG': str(VENDOR/'configs/tools.json'),
            'SHOPPING_GRPO_DIAGNOSTICS_PATH': str(out/'training_diagnostics.jsonl'),
            'VLLM_USE_FLASHINFER_SAMPLER': '0', 'PYTHONHASHSEED': '42', 'OMP_NUM_THREADS': '1',
            'SHOPPING_LENGTH_SHAPING_ENABLE': 'false'}


def portable(value):
    if isinstance(value, dict): return {k:portable(v) for k,v in value.items()}
    if isinstance(value, list): return [portable(v) for v in value]
    if isinstance(value, str):
        old = '/root/autodl-tmp/work/my_shopping_agent/upstream/shopping-grpo-longhorizon'
        value = value.replace(old+'/outputs/bounded_resume500_to650/runtime', str(VENDOR)).replace(old, str(VENDOR))
        if '/root/' in value or 'D:\\shopping_agent\\' in value: raise ValueError('Unmapped historical runtime path')
    return value


def training_config(arm, updates, model, output, resume=None, profile='standard', url='http://127.0.0.1:5700'):
    if updates not in [350,500,650,750,800]: raise ValueError('Unsupported fixed training boundary')
    if profile == 'b800_finish' and (arm != 'B' or updates != 800 or resume is None or resume.name != 'global_step_750'):
        raise ValueError('b800_finish requires arm B, target800 and complete step750 resume')
    cfg = portable(load(ROOT/'provenance/protocols/group_weight_b500_v1/historical_a_composed_config.json'))
    cfg['data'].update(train_files=str(VENDOR/'data/grpo/train.parquet'), val_files=str(VENDOR/'data/grpo/validation.parquet'))
    cfg['actor_rollout_ref']['model']['path'] = str(model)
    actor = cfg['actor_rollout_ref']['actor']
    actor['optim'].update(lr_warmup_steps=15, lr_warmup_steps_ratio=0.0, total_training_steps=updates)
    actor['checkpoint']['async_save'] = False
    cfg['trainer'].update(total_training_steps=updates, default_local_dir=str(output/'checkpoints'),
                          validation_data_dir=str(output/'validation'), experiment_name=f'delivery-{arm}-{updates}',
                          resume_mode='resume_path' if resume else 'disable', resume_from_path=str(resume) if resume else None,
                          val_before_train=resume is None, logger=['console'], max_actor_ckpt_to_keep=None)
    cfg['shopping_dynamic_sampling']['max_consecutive_skipped_updates'] = 50 if profile == 'b800_finish' else 10
    env = environment(output, url)
    env.update(GRPO_MODEL_PATH=str(model), GRPO_TRAIN_FILE=str(VENDOR/'data/grpo/train.parquet'),
               GRPO_VAL_FILE=str(VENDOR/'data/grpo/validation.parquet'), GRPO_OUTPUT_DIR=str(output/'checkpoints'),
               SHOPPING_DELIVERY_ARM=arm, SHOPPING_DELIVERY_WEIGHT_LOG=str(output/'weights.jsonl'))
    cfg['ray_kwargs']['ray_init'].update(address='local', runtime_env={'worker_process_setup_hook':'shopping_agent.worker.setup_worker','env_vars':env})
    cfg['actor_rollout_ref']['rollout']['trace']['experiment_name'] = f'delivery-{arm}-{updates}'
    return cfg, env


def check_model(path, sft=False, identity='archived'):
    if not (path/'config.json').is_file(): raise ValueError('Model config.json is missing')
    if not any((path/n).is_file() for n in ['model.safetensors','model.safetensors.index.json','pytorch_model.bin','pytorch_model.bin.index.json']):
        raise ValueError('Model weights/index are missing')
    if sft:
        if identity=='new-run':
            receipt=load(path/'delivery_identity.json')
            if receipt.get('role')!='new_SFT300' or receipt.get('steps')!=300:raise ValueError('Expected a new pipeline SFT300 identity receipt')
            for name,checksum in receipt['files'].items():
                if digest(path/name)!=checksum:raise ValueError('New SFT300 file changed: '+name)
            return sha_identity(receipt['files'])
        catalog = load(ROOT/'assets/models.json')
        expected = next(m['known_file_sha256'] for m in catalog['endpoints'] if m['endpoint']=='SFT300')
        for name, checksum in expected.items():
            if not (path/name).is_file() or digest(path/name) != checksum: raise ValueError('SFT300 identity mismatch: '+name)
        return sha_identity(expected)


def sha_identity(files):return hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()


def check_checkpoint(path, complete=True):
    names = ['actor/model_world_size_1_rank_0.pt','actor/fsdp_config.json']
    if complete: names += ['actor/optim_world_size_1_rank_0.pt','actor/extra_state_world_size_1_rank_0.pt','data.pt']
    if not re.fullmatch(r'global_step_[0-9]+', path.name): raise ValueError('Expected a global_step_N checkpoint directory')
    for name in names:
        p=path/name
        if not p.is_file() or p.stat().st_size==0: raise ValueError('Incomplete checkpoint: '+name)
        if p.suffix=='.pt':
            with zipfile.ZipFile(p) as archive:
                if not archive.namelist() or archive.testzip() is not None: raise ValueError('Checkpoint CRC failed: '+name)
    if load(path/'actor/fsdp_config.json').get('world_size') != 1: raise ValueError('Only historical world_size1 supported')


def commands(args):
    out=output_path(args.output) if hasattr(args,'output') else ROOT/'outputs'
    env=environment(out, getattr(args,'env_url','http://127.0.0.1:5700'))
    py=str(python_at(GPU)); cmd=[]; plan={'operation':args.command,'execute':args.execute,'cwd':str(ROOT),'env':env,'commands':cmd}
    if args.command=='train':
        model=args.model.resolve();plan.update(model=str(model),output=str(out),stage=args.stage)
        if args.stage=='sft':
            if args.resume:raise ValueError('Use the explicit upstream HF resume flow for SFT; --resume here is GRPO-only')
            cmd.append([py,str(VENDOR/'scripts/train_lora_sft.py'),'--model',str(model),'--train',str(VENDOR/'data/sft/train.jsonl'),
                        '--validation',str(VENDOR/'data/sft/validation.jsonl'),'--output',str(out/'adapter'),
                        '--max-length','24576','--epochs','3','--per-device-train-batch-size','1','--gradient-accumulation-steps','8',
                        '--learning-rate','0.0001','--warmup-ratio','0.03','--lora-r','16','--lora-alpha','32','--lora-dropout','0.05',
                        '--seed','42','--dtype','bf16','--gradient-checkpointing','--attention-implementation','sdpa'])
        else:
            resume=args.resume.resolve() if args.resume else None
            if resume and int(resume.name.rsplit('_',1)[-1])>=args.updates: raise ValueError('Resume step must precede target')
            cfg,env=training_config(args.arm,args.updates,model,out,resume,args.profile,args.env_url)
            plan.update(env=env,configuration=cfg,arm=args.arm,profile=args.profile,resume=str(resume) if resume else None,
                        config_path=str(out/'configs/train.yaml'),sft_identity=args.sft_identity)
            cmd.extend([[py,str(ROOT/'scripts/runtime_check.py'),'--config',str(out/'configs/train.yaml')],
                        [py,'-m','verl.trainer.main_ppo','--config-path='+str(out/'configs'),'--config-name=train']])
    elif args.command=='export':
        base=args.base_model.resolve();plan.update(base_model=str(base),kind=args.kind,output=str(out),sft_identity=args.sft_identity)
        if args.kind=='sft':
            if args.adapter is None: raise ValueError('SFT export requires --adapter')
            plan['adapter']=str(args.adapter.resolve())
            cmd.append([py,str(VENDOR/'scripts/merge_lora_adapter.py'),'--base-model',str(base),'--adapter',plan['adapter'],'--output',str(out/'merged'),'--bf16'])
        else:
            if args.checkpoint is None: raise ValueError('GRPO export requires --checkpoint')
            plan['checkpoint']=str(args.checkpoint.resolve())
            cmd.extend([[py,str(ROOT/'scripts/fsdp_export.py'),'--actor',str(args.checkpoint.resolve()/'actor'),'--output',str(out/'hf_unmerged')],
                        [py,str(VENDOR/'scripts/merge_lora_adapter.py'),'--base-model',str(out/'hf_unmerged'),'--adapter',str(out/'hf_unmerged/lora_adapter'),'--output',str(out/'merged'),'--bf16']])
    elif args.command=='evaluate':
        bench=VENDOR/('data/grpo/validation.jsonl' if args.suite=='dev50' else 'data/evaluation/tasks.jsonl')
        cmd.extend([[py,str(VENDOR/'scripts/evaluate_shop_benchmark.py'),'--benchmark',str(bench),'--output',str(out/'trajectories.jsonl'),
                    '--summary',str(out/'summary.json'),'--base-url',args.env_url,'--model',args.served_model,'--llm-base-url',args.llm_base_url,
                    '--api-key','@env:'+args.api_key_env,'--max-steps','35','--temperature','0','--top-p','1','--max-tokens','512',
                    '--context-window','24576','--context-safety-margin','512','--observation-token-budget','1536',
                    '--observation-detail-token-budget','4096','--observation-generic-token-budget','768','--observation-search-top-k','20'],
                    [py,str(VENDOR/'scripts/build_eval_report.py'),'--run-dir',str(out)]])
        plan.update(suite=args.suite,expected_tasks=50 if args.suite=='dev50' else 200,output=str(out))
        plan['benchmark']=str(bench)
    elif args.command=='serve':
        cmd.append([py,'-m','vllm.entrypoints.openai.api_server','--model',str(args.model.resolve()),'--served-model-name',args.served_model,
                    '--port',str(args.port),'--max-model-len','24576','--enable-auto-tool-choice','--tool-call-parser','qwen3_coder'])
    elif args.command=='environment':
        if args.action=='build':
            plan['prepare_products']=True
            cmd.append([str(python_at(ENV)),str(VENDOR/'environments/ShopSimulator/shop_env/scripts/build_index.py'),
                        '--output',str(ROOT/'outputs/environment/products.sqlite3'),'--manifest',str(ROOT/'outputs/environment/products.manifest.json')])
            plan['cwd']=str(VENDOR/'environments/ShopSimulator/shop_env')
            env['PYTHONPATH']=str(VENDOR/'environments/ShopSimulator/shop_env')
        else:
            plan['cwd']=str(VENDOR/'environments/ShopSimulator/shop_env/shop_env')
            env.update(SHOP_ENVIRONMENT_VERSION='shopsimulator-environment-v2.1',SHOP_ENV_CONFIG=str(VENDOR/'environments/ShopSimulator/shop_env/configs/environment.json'),
                       SHOP_SEARCH_INDEX=str(ROOT/'outputs/environment/products.sqlite3'),SHOP_MAX_STEPS='35',SHOPSIM_ENV_SLOTS='8',SHOPSIM_PORT=str(args.port))
            cmd.append([str(python_at(ENV)),str(VENDOR/'environments/ShopSimulator/shop_env/shop_env/pack_api.py')])
    return plan


def install(args):
    if args.profile=='cpu': cmd=[[sys.executable,'-m','venv','--without-pip',str(ROOT/'.venv-cpu')]]
    elif args.profile=='gpu':
        cmd=[['uv','sync','--frozen','--project',str(VENDOR),'--python','3.12','--extra','sft','--extra','grpo'],
             [str(python_at(GPU)),str(ROOT/'scripts/install_compat.py')]]
    else:
        cmd=[['uv','venv','--python','3.10',str(ENV)],['uv','pip','install','--python',str(python_at(ENV)),'-r',str(VENDOR/'environments/ShopSimulator/shop_env/requirements.txt')]]
    plan={'operation':'install','profile':args.profile,'execute':args.execute,'commands':cmd,'env':{'UV_PROJECT_ENVIRONMENT':str(GPU)}}
    print(json.dumps(plan,indent=2))
    if args.execute:
        if args.profile!='cpu' and sys.platform!='linux': raise ValueError('GPU/environment historical install is Linux only')
        if args.profile=='cpu' and (ROOT/'.venv-cpu').exists(): raise ValueError('CPU environment already exists')
        env=os.environ.copy();env.update(plan['env'])
        for command in cmd:subprocess.run(command,cwd=ROOT,env=env,check=True)


def prepare_products():
    p=VENDOR/'environments/ShopSimulator/shop_env/data/items_eval_train.json'
    if not p.exists():
        p.write_bytes(gzip.decompress((p.parent/'fine_items_eval_train_all.json.gz').read_bytes()))
    expected=load(VENDOR/'data/environment.json')['product_data_sha256']
    if digest(p)!=expected:raise ValueError('Product content mismatch')


def execute(plan,args):
    if sys.platform!='linux': raise ValueError('GPU and ShopSimulator execution requires Linux; planning is cross-platform')
    from .cli import verify
    verify()
    if args.command=='train':
        identity=check_model(args.model.resolve(),sft=args.stage=='grpo',identity=args.sft_identity)
        if args.stage=='grpo':plan['sft_model_identity']=identity
        if args.resume:
            check_checkpoint(args.resume.resolve())
            source_plan=args.resume.resolve().parents[1]/'run_plan.json'
            if source_plan.exists():
                parent=load(source_plan)
                if parent.get('arm')!=args.arm or parent.get('sft_model_identity')!=identity:raise ValueError('Resume arm/SFT identity differs')
            elif args.resume_arm!=args.arm:raise ValueError('Historical checkpoint needs explicit matching --resume-arm after reviewing source receipts')
    if args.command=='export':
        check_model(args.base_model.resolve(),sft=args.kind=='grpo',identity=args.sft_identity)
        if args.kind=='grpo':check_checkpoint(args.checkpoint.resolve(),complete=False)
        else:
            adapter=args.adapter.resolve();run=load(adapter.parent/'run_plan.json');state=load(adapter/'checkpoint-300/trainer_state.json')
            if run.get('stage')!='sft' or Path(run['model']).resolve()!=args.base_model.resolve() or state.get('global_step')!=300:
                raise ValueError('SFT export requires this pipeline completed step300 adapter and matching base')
    if args.command=='serve':check_model(args.model.resolve())
    if args.command=='environment' and args.action=='serve' and not (ROOT/'outputs/environment/products.sqlite3').is_file():
        raise ValueError('Build the environment index first')
    out=Path(plan['output']) if 'output' in plan else None
    if out:
        out.mkdir(parents=True,exist_ok=True)
        (out/'run_plan.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    if 'configuration' in plan:
        path=Path(plan['config_path']);path.parent.mkdir(parents=True)
        path.write_text(json.dumps(plan['configuration'],ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    if plan.get('prepare_products'):prepare_products()
    env=os.environ.copy();env.update(plan['env'])
    for index,command in enumerate(plan['commands']):
        if args.command=='export' and args.kind=='grpo' and index==1:
            raw=out/'hf_unmerged';check_model(raw)
            config=load(raw/'lora_adapter/adapter_config.json')
            if int(config['r'])!=16 or int(config['lora_alpha'])!=32:raise ValueError('GRPO adapter configuration differs')
            import torch
            from safetensors import safe_open
            nonzero=False
            with safe_open(str(raw/'lora_adapter/adapter_model.safetensors'),framework='pt',device='cpu') as f:
                for key in f.keys():
                    tensor=f.get_tensor(key)
                    if not torch.isfinite(tensor).all():raise ValueError('Nonfinite exported adapter')
                    if '.lora_B.' in key and bool(torch.count_nonzero(tensor)):nonzero=True
            if not nonzero:raise ValueError('Exported adapter has no nonzero LoRA B')
        actual=[os.environ.get(a[5:],'EMPTY') if a.startswith('@env:') else a for a in command]
        if out:
            with (out/f'command_{index}.log').open('x',encoding='utf-8') as log:
                print('Running; log:',log.name,flush=True)
                result=subprocess.run(actual,cwd=plan['cwd'],env=env,stdout=log,stderr=subprocess.STDOUT)
            if result.returncode:
                (out/'execution_failed.json').write_text(json.dumps({'command_index':index,'exit_code':result.returncode})+'\n',encoding='utf-8')
                raise RuntimeError(f'Operation failed; inspect command_{index}.log')
        else:subprocess.run(actual,cwd=plan['cwd'],env=env,check=True)
    if args.command=='evaluate':
        rows=[json.loads(s) for s in (out/'trajectories.jsonl').read_text(encoding='utf-8').splitlines() if s.strip()]
        expected=[int(json.loads(s)['task_id']) for s in Path(plan['benchmark']).read_text(encoding='utf-8').splitlines() if s.strip()]
        if len(rows)!=plan['expected_tasks'] or [int(r['task_id']) for r in rows]!=expected:raise ValueError('Evaluation missing, duplicated or out of protocol order')
    if args.command=='train' and args.stage=='grpo':
        check_checkpoint(out/'checkpoints'/f'global_step_{args.updates}')
    if args.command=='export':
        check_model(out/'merged')
        files={p.name:digest(p) for p in sorted((out/'merged').iterdir()) if p.is_file()}
        receipt={'role':'new_SFT300' if args.kind=='sft' else 'GRPO_merged','steps':300 if args.kind=='sft' else None,'files':files,'source_plan':str(out/'run_plan.json')}
        (out/'merged/delivery_identity.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
    if out:(out/'execution_complete.json').write_text(json.dumps({'status':'completed','operation':args.command})+'\n',encoding='utf-8')


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    setup=sub.add_parser('install');setup.add_argument('--profile',choices=['cpu','gpu','environment'],required=True)
    train=sub.add_parser('train');train.add_argument('--stage',choices=['sft','grpo'],required=True);train.add_argument('--model',type=Path,required=True)
    train.add_argument('--arm',choices=['A','B','C'],default='A');train.add_argument('--updates',type=int,default=500);train.add_argument('--resume',type=Path)
    train.add_argument('--profile',choices=['standard','b800_finish'],default='standard')
    train.add_argument('--resume-arm',choices=['A','B','C'])
    export=sub.add_parser('export');export.add_argument('--kind',choices=['sft','grpo'],required=True);export.add_argument('--base-model',type=Path,required=True)
    export.add_argument('--adapter',type=Path);export.add_argument('--checkpoint',type=Path)
    for q in [train,export]:q.add_argument('--sft-identity',choices=['archived','new-run'],default='archived')
    ev=sub.add_parser('evaluate');ev.add_argument('--suite',choices=['dev50','final200'],required=True);ev.add_argument('--llm-base-url',default='http://127.0.0.1:8000/v1');ev.add_argument('--api-key-env',default='SHOPPING_LLM_API_KEY')
    serve=sub.add_parser('serve');serve.add_argument('--model',type=Path,required=True);serve.add_argument('--port',type=int,default=8000)
    env=sub.add_parser('environment');env.add_argument('--action',choices=['build','serve'],required=True);env.add_argument('--port',type=int,default=5700)
    for q in [train,export,ev]:q.add_argument('--output',type=Path,required=True)
    for q in [train,ev]:q.add_argument('--env-url',default='http://127.0.0.1:5700')
    for q in [ev,serve]:q.add_argument('--served-model',default='shopping-agent')
    for q in [setup,train,export,ev,serve,env]:q.add_argument('--execute',action='store_true')
    args=p.parse_args(argv)
    if args.command=='install':return install(args)
    plan=commands(args)
    print(json.dumps({k:v for k,v in plan.items() if k!='configuration'},ensure_ascii=False,indent=2))
    if args.execute:execute(plan,args)


if __name__=='__main__':main()
