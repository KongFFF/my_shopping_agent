"""Opt-in Ray worker setup for the evaluated A/B/C recipes."""
import importlib.util
import os
from pathlib import Path
import sys


def setup_worker():
    from shopping_grpo.training.grpo.compat import install_torch_padding_fallback
    install_torch_padding_fallback()
    arm=os.environ.get('SHOPPING_DELIVERY_ARM')
    if arm=='A':return
    if arm not in ('B','C'):raise ValueError('Missing evaluated experiment arm')
    name='b500' if arm=='B' else 'c500'
    root=Path(__file__).resolve().parents[2]
    folder=root/'provenance/method'/name/'overlay'
    sys.path.insert(0,str(folder))
    os.environ[name.upper()+'_WEIGHT_LOG']=os.environ['SHOPPING_DELIVERY_WEIGHT_LOG']
    spec=importlib.util.spec_from_file_location(name+'_hook',folder/(name+'_hook.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.setup_worker()
