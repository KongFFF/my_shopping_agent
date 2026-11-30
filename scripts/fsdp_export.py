"""Execute the historically verified single-rank FSDP export sequence."""
import argparse
from pathlib import Path
import runpy
import sys
import tempfile


def main():
    p=argparse.ArgumentParser();p.add_argument('--actor',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    import torch.distributed as dist
    with tempfile.TemporaryDirectory(dir=a.output.parent,prefix='gloo_export_') as temp:
        dist.init_process_group('gloo',init_method=Path(temp,'init').as_uri(),rank=0,world_size=1)
        try:
            sys.argv=['verl.model_merger','merge','--backend','fsdp','--local_dir',str(a.actor),'--target_dir',str(a.output),'--trust-remote-code','--use_cpu_initialization']
            runpy.run_module('verl.model_merger',run_name='__main__')
        finally:dist.destroy_process_group()


if __name__=='__main__':main()
