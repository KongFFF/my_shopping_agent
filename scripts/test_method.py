import os, subprocess, sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
env=os.environ.copy()
if sys.platform=="win32":
    env["MKL_THREADING_LAYER"]="SEQUENTIAL"
    env["OMP_NUM_THREADS"]="1"
raise SystemExit(subprocess.call([sys.executable,"-X","utf8","-m","unittest","discover","-s",str(root/"tests"),"-v"],cwd=root,env=env))
