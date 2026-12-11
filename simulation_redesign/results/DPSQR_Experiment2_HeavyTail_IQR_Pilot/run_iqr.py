"""Derivative pilot using the already verified redesign run_task and scoring code."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import runpy
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("phase", choices=("population", "pilot"))
parser.add_argument("--project-root", type=Path, default=HERE.parents[2])
args = parser.parse_args()
ROOT = args.project_root.resolve()
old = ROOT/"simulation_redesign/results/DPSQR_Experiment2_Redesign_Pilot"
source = old/"run_pilot.py"
saved_argv = sys.argv
sys.argv = [str(source), "population", "--project-root", str(ROOT)]
try:
    base = runpy.run_path(str(source))
finally:
    sys.argv = saved_argv

import numpy as np
from scipy.stats import norm, t
from threadpoolctl import threadpool_limits
from dpsqr.initialization import _clipped_product_scores
from dpsqr.privacy import rho_from_eps_delta

cfg = json.loads((HERE/"configs/pilot.json").read_text())
N,P,S = (cfg[k] for k in ("n","p","s"))
XI = base["XI"]
TAUS, EPS, K = base["TAUS"], base["EPS"], base["K"]
q75 = norm.ppf(.75)
SCALES = {d: 1. if df is None else q75/t.ppf(.75,df) for d,df in cfg["df"].items()}
Q = [.5,.75,.9,.95,.99,.999]
WRITE = base["write_csv"]
atomic = base["atomic_json"]
seed = base["seed"]
prior_raw = old/"raw_results/screening_replicates.csv"
references = [HERE/"run_iqr.py", HERE/"configs/pilot.json", *base["SOURCE"], prior_raw]
IDENTITY = hashlib.sha256(b"".join(path.read_bytes() for path in references)).hexdigest()


def generate(distribution,n,p,value):
    if distribution=="Gaussian":
        return base["simulate"]("2A",0,n,p,value)
    rng = np.random.default_rng(value)
    X = np.empty((n,p),order="F")
    X[:,0] = 1
    for start in range(1,p,64):
        block = X[:,start:start+64]
        block[:] = rng.standard_t(cfg["df"][distribution],size=block.shape[::-1]).T*SCALES[distribution]
    y = 1+X[:,1:6]@np.array(cfg["slopes"])+rng.normal(0,cfg["normal_error_sd"],n)
    return X,y


def distribution_diagnostics(X,y,distribution,rep,phase):
    last = min(X.shape[1],6+cfg["inactive_diagnostic_columns"])
    rows = []
    clipping = []
    for group, data in (("active",X[:,1:6]),("inactive_diagnostic",X[:,6:last])):
        for quantity, values in (("X", data), ("XY", data*y[:,None])):
            qs = np.quantile(np.abs(values),Q)
            qlo,qhi = np.quantile(values,[.25,.75])
            for q,v in zip(Q,qs):
                rows.append(dict(distribution=distribution,rep=rep,phase=phase,group=group,
                                 quantity=quantity,columns=data.shape[1],q=q,value=v,
                                 signed_iqr=qhi-qlo,observations=values.size))
    for q,v in zip(Q,np.quantile(np.abs(y),Q)):
        rows.append(dict(distribution=distribution,rep=rep,phase=phase,group="response",
                         quantity="Y",columns=1,q=q,value=v,signed_iqr=np.subtract(*np.quantile(y,[.75,.25])),
                         observations=y.size))
    for j in range(1,last):
        raw = X[:,j]*y
        clipped = np.clip(raw,-XI,XI)
        pos = np.maximum(clipped,0).mean()
        neg = np.minimum(clipped,0).mean()
        clipping.append(dict(distribution=distribution,rep=rep,phase=phase,variable=j,
                             group="active" if j<=5 else "inactive_diagnostic",
                             clip_rate=np.mean(np.abs(raw)>XI),positive=pos,negative=neg,
                             signed=pos+neg,effective=abs(pos+neg)))
    return rows,clipping


def population():
    rows, diag, clipping = [], [], []
    for distribution in SCALES:
        value = seed(cfg["seed"],"population_iqr",distribution)
        X,y = generate(distribution,cfg["population_n"],7,value)
        assert np.isfinite(X).all() and np.isfinite(y).all()
        d,c = distribution_diagnostics(X,y,distribution,-1,"population")
        diag.extend(d)
        clipping.extend(c)
        blocks = list(zip(np.array_split(X,cfg["population_blocks"]),np.array_split(y,cfg["population_blocks"])))
        product = _clipped_product_scores(X,y,XI)
        product_blocks = [_clipped_product_scores(x,z,XI) for x,z in blocks]
        for tau in TAUS:
            scores = base["paired_rank_scores"](X,y,tau)
            rank_blocks = [base["paired_rank_scores"](x,z,tau) for x,z in blocks]
            for kind in K:
                utility = product if kind=="product" else scores[kind][0]
                draws = np.stack(product_blocks if kind=="product" else [b[kind][0] for b in rank_blocks])
                mcse = draws.std(axis=0,ddof=1)/math.sqrt(len(blocks))
                sens = {"rank":1/N,"integrated":(2*max(tau,1-tau)+max(tau,1-tau)**2)/N,
                        "product":2*XI/N}[kind]
                order = np.argsort(-utility[1:6],kind="stable")+1
                for eps in EPS:
                    rho = rho_from_eps_delta(eps*.75,N**-1.1/3)
                    b = sens*math.sqrt(2*(S-1)/rho)
                    for j in range(1,7):
                        u = utility[j] if j<=5 else 0.
                        rows.append(dict(distribution=distribution,tau=tau,epsilon=eps,kind=kind,
                                         variable=j,population_score=u,empirical_proxy=utility[j],
                                         block_mcse_approx=mcse[j],sensitivity=sens,laplace_scale=b,
                                         weakest=int(order[-1]),active_order=" ".join(map(str,order)),
                                         gap=utility[order[-1]],G=utility[order[-1]]/b,score_over_b=u/b,
                                         seed=str(value)))
        print("population",distribution,"scale",SCALES[distribution],flush=True)
    WRITE(HERE/"Population_Score_Diagnostics.csv",rows)
    WRITE(HERE/"raw_results/population_distributions.csv",diag)
    WRITE(HERE/"raw_results/population_clipping.csv",clipping)
    atomic(HERE/"configs/population_complete.json",dict(identity=IDENTITY,scales=SCALES))


def validate_reference():
    prior = json.loads((old/"configs/pilot.json").read_text())
    keys = ("n","p","s","intercept","tau","epsilon","repeats","delta_exponent",
            "screen_epsilon_fraction","screen_delta_divisor","slopes","normal_error_sd")
    assert all(cfg[k]==prior[k] for k in keys)
    for rep in range(10):
        check = json.loads((old/"checkpoints"/f"2A-0-{rep}.json").read_text())
        assert len(check["rows"])==36
        keys_seen = {(r["kind"],r["private"],r["tau"],r["nominal_epsilon"]) for r in check["rows"]}
        assert keys_seen=={(k,a,tau,eps) for k in K for a in (True,False) for tau in TAUS for eps in EPS}
        assert all(r["train_seed"]==str(seed(prior["seed"],"pilot","train","2A",0,rep)) for r in check["rows"])
    return prior


def pilot():
    assert json.loads((HERE/"configs/population_complete.json").read_text())["identity"]==IDENTITY
    prior = validate_reference()
    context = base["run_task"].__globals__
    # Verify the previous adapter with its original model before replacing only
    # the data generator and random root in this process.
    base["verify"]()
    context["cfg"] = dict(prior,seed=cfg["seed"])
    new_rows, distributions, clips = [], [], []
    for distribution in SCALES:
        for rep in range(cfg["repeats"]):
            path = HERE/"checkpoints"/f"{distribution}-{rep:02}.json"
            if path.exists():
                result = json.loads(path.read_text())
                if result["identity"]!=IDENTITY or result["distribution"]!=distribution or result["rep"]!=rep:
                    raise ValueError(f"Checkpoint mismatch: {path}")
            else:
                cache = {}
                def dataset(design,level,n,p,value):
                    X,y = generate(distribution,n,p,value)
                    cache.update(X=X,y=y)
                    return X,y
                start = perf_counter()
                if distribution=="Gaussian":
                    previous = json.loads((old/"checkpoints"/f"2A-0-{rep}.json").read_text())
                    value = seed(prior["seed"],"pilot","train","2A",0,rep)
                    X,y = generate(distribution,N,P,value)
                    result = dict(rows=previous["rows"],screening_seconds=previous["seconds"],
                                  rss=previous["rss"],source="archived Gaussian")
                else:
                    context["simulate"] = dataset
                    with np.errstate(over="raise",invalid="raise",divide="raise"):
                        batch = base["run_task"](dict(key=(distribution,0,rep)))
                    X,y = cache.pop("X"),cache.pop("y")
                    result = dict(rows=batch["rows"],screening_seconds=batch["seconds"],
                                  rss=batch["rss"],source="new screening")
                if not np.isfinite(X[:,1:]).all() or not np.isfinite(y).all():
                    raise FloatingPointError(f"Nonfinite unmodified simulation values: {distribution} {rep}")
                with np.errstate(over="raise",invalid="raise",divide="raise"):
                    ds,cs = distribution_diagnostics(X,y,distribution,rep,"pilot")
                max_x = max(abs(float(X.min())),abs(float(X.max())))
                max_y = np.abs(y).max()
                result.update(distribution=distribution,rep=rep,identity=IDENTITY,
                              distributions=ds,clipping=cs,job_seconds=perf_counter()-start,
                              max_abs_x=max_x,max_abs_y=max_y,diagnostic_process_peak_rss=base["memory_peak"]())
                for r in result["rows"]:
                    assert math.isclose(sum(x["effective"] for x in cs[:5]),
                                        sum(r[f"score_x{j}"] for j in range(1,6)),
                                        abs_tol=1e-10) if r["kind"]=="product" else True
                atomic(path,result)
                del X,y
                print(distribution,rep,result["source"],f"{result['job_seconds']:.2f}s",
                      f"max|X|={max_x:.5g}",flush=True)
            for row in result["rows"]:
                new_rows.append(dict(row,distribution=distribution,source=result["source"],
                                     screening_seconds=result["screening_seconds"],job_seconds=result["job_seconds"],
                                     worker_peak_rss=result["rss"],max_abs_x=result["max_abs_x"],
                                     max_abs_y=result["max_abs_y"],
                                     diagnostic_process_peak_rss=result["diagnostic_process_peak_rss"]))
            distributions.extend(result["distributions"])
            clips.extend(result["clipping"])
    assert len(new_rows)==1080
    WRITE(HERE/"raw_results/screening_replicates.csv",new_rows)
    WRITE(HERE/"raw_results/pilot_distributions.csv",distributions)
    WRITE(HERE/"raw_results/pilot_clipping.csv",clips)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        print("PID",os.getpid(),"identity",IDENTITY,"phase",args.phase,flush=True)
        {"population":population,"pilot":pilot}[args.phase]()
