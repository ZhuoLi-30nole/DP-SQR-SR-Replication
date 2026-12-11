"""Run the revised screening study without changing its scientific grid."""
import argparse, os, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=["quick","pilot","formal"],default="pilot")
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--authorize-formal",action="store_true")
    a=p.parse_args()
    if a.mode=="formal" and not a.authorize_formal:
        p.error("Formal execution requires explicit authorization.")
    if a.workers<1: p.error("workers must be positive")
    env=dict(os.environ,DPSQR_SCREEN_MODE=a.mode,DPSQR_SCREEN_OUTPUT=str(a.output.resolve()))
    script=ROOT/"simulation_redesign/results/DPSQR_Experiment2_n30000_p36000_Pilot/run.py"
    subprocess.run([sys.executable,str(script),"--workers",str(a.workers)],env=env,check=True,cwd=ROOT)
