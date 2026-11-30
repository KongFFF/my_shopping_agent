"""Run the pinned runtime checks against the exact generated configuration."""
import argparse
import importlib.util
from pathlib import Path
import sys

root=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);args=p.parse_args()
sys.path[:0]=[str(root/'src'),str(root/'vendor/shopping-grpo/src')]
from omegaconf import OmegaConf
spec=importlib.util.spec_from_file_location('pinned_runtime_check',root/'vendor/shopping-grpo/scripts/check_grpo_runtime.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
module.compose_runtime_config=lambda overrides:OmegaConf.load(args.config)
module.main()
