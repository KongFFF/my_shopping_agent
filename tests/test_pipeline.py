import argparse
import copy
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from shopping_agent import runtime_ops as ops


class PipelineTests(unittest.TestCase):
    def args(self,command,**kw):
        values=dict(command=command,output=ROOT/'outputs/test_new_run',execute=False,env_url='http://127.0.0.1:5700',
                    model=ROOT/'assets/models/sft300',stage='grpo',arm='B',updates=500,resume=None,profile='standard',
                    sft_identity='archived',kind='grpo',base_model=ROOT/'assets/models/sft300',checkpoint=ROOT/'assets/models/b500/global_step_500',
                    adapter=None,suite='dev50',llm_base_url='http://127.0.0.1:8000/v1',served_model='shopping-agent',api_key_env='TEST_SECRET',resume_arm=None)
        values.update(kw);return argparse.Namespace(**values)

    def test_training_uses_actual_configuration_and_preserves_warmup(self):
        for arm,gamma in [('A',1),('B',2),('C',4)]:
            p=ops.commands(self.args('train',arm=arm,updates=650,resume=ROOT/'outputs/prior/checkpoints/global_step_500'))
            c=p['configuration']
            self.assertEqual(c['model_engine'],'dp')
            self.assertEqual(c['actor_rollout_ref']['actor']['optim']['lr_warmup_steps'],15)
            self.assertEqual(c['trainer']['total_training_steps'],650)
            self.assertFalse(c['trainer']['val_before_train'])
            self.assertEqual(c['ray_kwargs']['ray_init']['runtime_env']['env_vars']['SHOPPING_DELIVERY_ARM'],arm)
            self.assertIn('shopping_agent.worker.setup_worker',json.dumps(c))
            self.assertNotIn('/root/autodl',json.dumps(c))

    def test_b800_tail_is_explicit_and_guarded(self):
        with self.assertRaises(ValueError):ops.commands(self.args('train',updates=800,profile='b800_finish'))
        p=ops.commands(self.args('train',updates=800,profile='b800_finish',resume=ROOT/'outputs/prior/checkpoints/global_step_750'))
        self.assertEqual(p['configuration']['shopping_dynamic_sampling']['max_consecutive_skipped_updates'],50)

    def test_sft_explicit_arguments_no_automatic_merge(self):
        p=ops.commands(self.args('train',stage='sft'))
        self.assertEqual(len(p['commands']),1)
        cmd=p['commands'][0]
        self.assertEqual(cmd[cmd.index('--max-length')+1],'24576')
        self.assertEqual(cmd[cmd.index('--gradient-accumulation-steps')+1],'8')

    def test_export_has_two_stages_and_correct_base(self):
        p=ops.commands(self.args('export'))
        self.assertEqual(len(p['commands']),2)
        cmd=p['commands'][1]
        self.assertEqual(cmd[cmd.index('--base-model')+1],str(self.args('export').output/'hf_unmerged'))
        self.assertEqual(Path(cmd[cmd.index('--adapter')+1]).parts[-2:],('hf_unmerged','lora_adapter'))
        self.assertNotIn('Qwen/',str(p))

    def test_fixed_evaluation_protocol_and_secret_not_serialized(self):
        with patch.dict(os.environ,{'TEST_SECRET':'not_for_plan'}):
            for suite,n in [('dev50',50),('final200',200)]:
                p=ops.commands(self.args('evaluate',suite=suite))
                self.assertEqual(p['expected_tasks'],n)
                self.assertNotIn('not_for_plan',json.dumps(p))
                cmd=p['commands'][0]
                for arg,value in [('--temperature','0'),('--max-tokens','512'),('--max-steps','35'),('--observation-token-budget','1536')]:
                    self.assertEqual(cmd[cmd.index(arg)+1],value)
                self.assertNotIn('--context-compaction',cmd)
                rows=[json.loads(s) for s in Path(cmd[cmd.index('--benchmark')+1]).read_text().splitlines() if s.strip()]
                self.assertEqual(len(rows),n)

    def test_all_plans_have_no_execution_side_effect(self):
        with patch('subprocess.run',side_effect=AssertionError('Planning attempted execution')):
            for command in ['train','export','evaluate']:
                p=ops.commands(self.args(command))
                self.assertFalse(p['execute'])
                self.assertFalse(self.args(command).output.exists())

    def test_output_and_checkpoint_validation(self):
        with self.assertRaises(ValueError):ops.output_path(ROOT/'evidence/new')
        with tempfile.TemporaryDirectory() as folder:
            ck=Path(folder)/'global_step_500';(ck/'actor').mkdir(parents=True)
            (ck/'actor/fsdp_config.json').write_text('{"world_size":1}')
            with self.assertRaises(ValueError):ops.check_checkpoint(ck)

    def test_new_sft_identity_is_distinct_and_content_bound(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder);(p/'config.json').write_text('{}');(p/'model.safetensors').write_bytes(b'fixture')
            files={n:ops.digest(p/n) for n in ['config.json','model.safetensors']}
            (p/'delivery_identity.json').write_text(json.dumps({'role':'new_SFT300','steps':300,'files':files}))
            self.assertEqual(ops.check_model(p,sft=True,identity='new-run'),ops.sha_identity(files))
            (p/'model.safetensors').write_bytes(b'changed')
            with self.assertRaises(ValueError):ops.check_model(p,sft=True,identity='new-run')

    def test_real_hook_configuration_guards_accept_each_profile(self):
        class Config(dict):
            def __getattr__(self,name):return self[name]
        def config(value):
            if isinstance(value,dict):return Config({k:config(v) for k,v in value.items()})
            if isinstance(value,list):return [config(v) for v in value]
            return value
        for arm,name in [('B','b500'),('C','c500')]:
            folder=ROOT/'provenance/method'/name/'overlay'
            sys.path.insert(0,str(folder))
            spec=importlib.util.spec_from_file_location(name+'_integration_hook',folder/(name+'_hook.py'))
            module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
            cfg,_=ops.training_config(arm,500,ROOT/'assets/models/sft300',ROOT/'outputs/test_new_run')
            module.validate_config(config(cfg))


if __name__=='__main__':unittest.main()
