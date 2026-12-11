"""Quantile-specific design. Reuse validated score and peeling adapters."""
import argparse
from hashlib import sha256
from itertools import product
import json
import math
import os
from pathlib import Path
import runpy
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("phase",choices=("population","pilot"))
parser.add_argument("--project-root",type=Path,default=HERE.parents[2])
args = parser.parse_args()
ROOT = args.project_root.resolve()
source = ROOT/"simulation_redesign/results/DPSQR_Experiment2_Redesign_Pilot/run_pilot.py"
argv = sys.argv
sys.argv = [str(source),"population","--project-root",str(ROOT)]
try:
    old = runpy.run_path(str(source))
finally:
    sys.argv = argv

import numpy as np
from scipy.special import ndtri
from threadpoolctl import threadpool_limits
from dpsqr.initialization import _clipped_product_scores
from dpsqr.privacy import rho_from_eps_delta

cfg = json.loads((HERE/"configs/pilot.json").read_text())
N,P,S = (cfg[k] for k in ("n","p","s"))
TAUS,EPS,K = cfg["tau"],cfg["epsilon"],old["K"]
assert (N,P,S,TAUS,EPS)==(old["N"],old["P"],old["S"],old["TAUS"],old["EPS"])
assert cfg["delta_exponent"]==old["cfg"]["delta_exponent"]
assert cfg["screen_epsilon_fraction"]==old["cfg"]["screen_epsilon_fraction"]
assert cfg["screen_delta_divisor"]==old["cfg"]["screen_delta_divisor"]
XI = old["XI"]
seed,atomic,write = (old[k] for k in ("seed","atomic_json","write_csv"))
inputs = [HERE/"run_pilot.py",HERE/"configs/pilot.json",*old["SOURCE"]]
identity = sha256(b"".join(f.read_bytes() for f in inputs)).hexdigest()


def data(a,n,p,value):
    rng = np.random.default_rng(value)
    X = np.empty((n,p),order="F")
    X[:,0] = 1
    span = math.sqrt(3)
    for start in range(1,p,64):
        b = X[:,start:start+64]
        b[:] = rng.uniform(-span,span,size=b.shape[::-1]).T
    scale = cfg["base_scale"]+a*(X[:,4]+X[:,5])/span
    assert np.min(scale)>0
    y = X[:,1:4]@np.array(cfg["location_slopes"])+scale*rng.normal(0,cfg["error_sd"],n)
    return X,y


def active(tau):
    return 3 if tau==.5 else 5


def sensitivity(kind,tau):
    c = max(tau,1-tau)
    return {"rank":1/N,"integrated":(2*c+c*c)/N,"product":2*XI/N}[kind]


def population():
    rows, coef = [], []
    for a in cfg["a"]:
        value = seed(cfg["root_seed"],"quantile_specific","population",a)
        X,y = data(a,cfg["population_n"],7,value)
        assert np.isfinite(X).all() and np.isfinite(y).all()
        block_data = list(zip(np.array_split(X,cfg["population_blocks"]),np.array_split(y,cfg["population_blocks"])))
        prod = _clipped_product_scores(X,y,XI)
        prod_blocks = [_clipped_product_scores(x,z,XI) for x,z in block_data]
        signed = np.clip(X[:,1:7]*y[:,None],-XI,XI)
        for tau in TAUS:
            k = active(tau)
            z = ndtri(tau)
            coef.append(dict(a=a,tau=tau,intercept=2*z,x1=1,x2=1,x3=1,
                             x4=a*z/math.sqrt(3),x5=a*z/math.sqrt(3),all_remaining_slopes=0))
            rank = old["paired_rank_scores"](X,y,tau)
            rank_blocks = [old["paired_rank_scores"](x,u,tau) for x,u in block_data]
            for kind in K:
                utility = prod if kind=="product" else rank[kind][0]
                proxies = np.stack(prod_blocks if kind=="product" else [b[kind][0] for b in rank_blocks])
                se = proxies.std(axis=0,ddof=1)/math.sqrt(len(block_data))
                pop = utility[1:7].copy()
                pop[5] = 0.
                if kind=="product" or tau==.5:
                    pop[3:5] = 0.
                weakest = int(np.argmin(pop[:k])+1)
                tied_weakest = " ".join(str(j+1) for j in range(k) if pop[j]==pop[weakest-1])
                d = sensitivity(kind,tau)
                for eps in EPS:
                    rho = rho_from_eps_delta(cfg["screen_epsilon_fraction"]*eps,
                                            N**(-cfg["delta_exponent"])/cfg["screen_delta_divisor"])
                    b = d*math.sqrt(2*(S-1)/rho)
                    for j in range(1,7):
                        rows.append(dict(a=a,tau=tau,epsilon=eps,kind=kind,variable=j,
                            true_active=j<=k,population_score=pop[j-1],empirical_proxy=utility[j],
                            block_mcse_approx=se[j],product_signed_mc_mean=signed[:,j-1].mean() if kind=="product" else None,
                            product_signed_mc_se=signed[:,j-1].std(ddof=1)/math.sqrt(len(y)) if kind=="product" else None,
                            weakest_active=tied_weakest,gap=pop[weakest-1],G=pop[weakest-1]/b,
                            sensitivity=d,laplace_scale=b,score_over_b=pop[j-1]/b,seed=str(value)))
        print("population finished a",a,flush=True)
    write(HERE/"Population_Score_Diagnostics.csv",rows)
    write(HERE/"True_Quantile_Coefficients.csv",coef)
    atomic(HERE/"configs/population_complete.json",dict(identity=identity))


def batch(a,rep):
    started = perf_counter()
    value = seed(cfg["root_seed"],"quantile_specific","train",a,rep)
    X,y = data(a,N,P,value)
    gen = perf_counter()-started
    assert np.isfinite(X).all() and np.isfinite(y).all()
    t = perf_counter()
    utilities = old["score_all_quantiles"](X,y)
    joint = perf_counter()-t
    t = perf_counter()
    prod = old["screening_scores"]("product",X,y,.5)
    prod_time = perf_counter()-t
    rows = []
    for tau in TAUS:
        k = active(tau)
        boundary = S-k
        scores = dict(utilities[tau],product=prod)
        for kind,(u,d) in scores.items():
            assert d==sensitivity(kind,tau)
            null = np.partition(u[1+k:],-boundary)[-boundary:]
            weak = float(np.min(u[1:k+1]))
            gap = weak-float(null.min())
            ranks = [1+np.count_nonzero(u[1:]>u[j])+np.count_nonzero(u[1:j]==u[j]) for j in range(1,6)]
            for eps,private in product(EPS,(False,True)):
                stream = seed(cfg["root_seed"],"quantile_specific","peeling",a,rep,tau,eps,kind,private)
                t = perf_counter()
                support,ledger = old["ledger"](kind,(u,d),X,y,tau,eps,stream,private)
                peel = perf_counter()-t
                hits = np.isin(np.arange(1,6),support)
                b = ledger["laplace_scale"]
                assert len(support)==S and support[0]==0 and ledger["candidates"]==11999
                rows.append(dict(a=a,rep=rep,tau=tau,epsilon=eps,kind=kind,private=private,
                    train_seed=str(value),screen_seed=str(stream),support=" ".join(map(str,support)),
                    active_count=k,null_order=boundary,coverage=int(hits[:k].all()),
                    recall=hits[:k].mean(),location_coverage=int(hits[:3].all()),
                    scale_both=int(hits[3:].all()),scale_any=int(hits[3:].any()),
                    scale_mean=hits[3:].mean(),scale_role="inactive" if k==3 else "active",
                    **{f"x{j}":int(hits[j-1]) for j in range(1,6)},
                    **{f"rank_x{j}":int(ranks[j-1]) for j in range(1,6)},
                    **{f"score_x{j}":float(u[j]) for j in range(1,6)},
                    **{f"score_x{j}_over_b":float(u[j]/b) if b else None for j in range(1,6)},
                    weakest_active=int(np.argmin(u[1:k+1])+1),minimum_active=weak,
                    max_inactive=float(null.max()),capacity_inactive=float(null.min()),
                    gap_max=weak-float(null.max()),gap_capacity=gap,gap_capacity_over_b=gap/b if b else None,
                    Gap_X4_capacity=float(u[4]-null.min()),Gap_X5_capacity=float(u[5]-null.min()),
                    Gap_X4_capacity_over_b=float((u[4]-null.min())/b) if b else None,
                    Gap_X5_capacity_over_b=float((u[5]-null.min())/b) if b else None,
                    generation_seconds=gen,joint_sort_seconds=joint,product_seconds=prod_time,peeling_seconds=peel,
                    epsilon_screen=ledger["epsilon"],delta_screen=ledger["delta"],
                    **{name:ledger[name] for name in ("laplace_scale","sensitivity","rho","rounds","candidates")}))
    return dict(identity=identity,a=a,rep=rep,rows=rows,seconds=perf_counter()-started,rss=old["memory_peak"]())


def pilot():
    assert json.loads((HERE/"configs/population_complete.json").read_text())["identity"]==identity
    old["verify"]()
    # Median must exclude the scale variables from true support and count the
    # ninth rather than the seventh strongest null in the candidate competition.
    assert [(active(tau),S-active(tau)) for tau in TAUS]==[(5,7),(3,9),(5,7)]
    rows=[]
    for a,rep in product(cfg["a"],range(cfg["repeats"])):
        path = HERE/"checkpoints"/f"a{a}-{rep:02}.json"
        if path.exists():
            r = json.loads(path.read_text())
            assert (r["identity"],r["a"],r["rep"],len(r["rows"]))==(identity,a,rep,36)
        else:
            with np.errstate(over="raise",invalid="raise",divide="raise"):
                r = batch(a,rep)
            atomic(path,r)
            print("pilot",a,rep,round(r["seconds"],2),"seconds",flush=True)
        rows.extend(dict(x,batch_seconds=r["seconds"],worker_peak_rss=r["rss"]) for x in r["rows"])
    assert len(rows)==720
    write(HERE/"raw_results/screening_replicates.csv",rows)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        print("PID",os.getpid(),"phase",args.phase,"identity",identity,flush=True)
        {"population":population,"pilot":pilot}[args.phase]()
