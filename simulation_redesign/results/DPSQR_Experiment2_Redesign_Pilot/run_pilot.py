"""Isolated DPSQR Experiment 2 redesign, pilot only."""
import argparse
import csv
from hashlib import sha256
import itertools
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from threadpoolctl import threadpool_limits, threadpool_info

HERE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--project-root", type=Path, default=HERE.parents[2])
parser.add_argument("phase", choices=("population", "pilot"))
args = parser.parse_args()
ROOT = args.project_root.resolve()
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from dpsqr.study import atomic_json
from simulation_redesign.fit import paired_rank_scores, screening_scores, screen
from simulation_redesign.runner import seed, memory_peak
from dpsqr.selection import rank_and_cqs_utilities

cfg = json.loads((HERE/"configs/pilot.json").read_text())
K = ("rank", "integrated", "product")
TAUS = cfg["tau"]
EPS = cfg["epsilon"]
N, P, S = (cfg[k] for k in ("n","p","s"))
XI = math.sqrt(math.log(N*P))
DELTA = N**-cfg["delta_exponent"]
BETA = np.array(cfg["slopes"])
SOURCE = [HERE/"run_pilot.py", HERE/"configs/pilot.json", *[
    ROOT/name for name in ("simulation_redesign/fit.py", "simulation_redesign/runner.py",
                           "src/dpsqr/selection.py", "src/dpsqr/initialization.py",
                           "src/dpsqr/privacy.py", "src/dpsqr/study.py")]]
IDENTITY = sha256(b"".join(x.read_bytes() for x in SOURCE)).hexdigest()


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def simulate(design, level, n, p, value):
    rng = np.random.default_rng(value)
    X = np.empty((n,p), order="F")
    X[:,0] = 1
    if design == "2A":
        for start in range(1,p,64):
            block = X[:,start:start+64]
            z = rng.standard_normal(block.shape[::-1]).T
            if level:
                z[rng.random(block.shape[::-1]).T < level] *= cfg["contamination_sd"]
            block[:] = z/math.sqrt(1+(cfg["contamination_sd"]**2-1)*level)
    else:
        for start in range(1,p,64):
            block = X[:,start:start+64]
            block[:] = rng.uniform(-math.sqrt(3),math.sqrt(3),block.shape[::-1]).T
        x1 = X[:,1]
        X[:,2] = -level*x1+cfg["quadratic_a"]*(x1*x1-1)+rng.normal(0,cfg["v_sd"],n)
    y = 1+X[:,1:6]@BETA+rng.normal(0,cfg["normal_error_sd"],n)
    return X, y


def scenario(tau):
    return dict(intercept=True, s=S, tau=tau)


def ledger(kind, prepared, X, y, tau, eps, value, private=True):
    stage = (cfg["screen_epsilon_fraction"]*eps, DELTA/cfg["screen_delta_divisor"])
    return screen(kind,X,y,scenario(tau),stage,np.random.default_rng(value),
                  private,common=True,prepared=prepared)


def population():
    rows = []
    for design, levels in cfg["designs"].items():
        for level in levels:
            value = seed(cfg["seed"],"population",design,level)
            X,y = simulate(design,level,cfg["population_n"],7,value)
            product = screening_scores("product", X, y, .5)[0]  # use public high-dimensional clip below
            from dpsqr.initialization import _clipped_product_scores
            product = _clipped_product_scores(X,y,XI)
            blocks = [(x,z) for x,z in zip(np.array_split(X,cfg["population_blocks"]),
                                          np.array_split(y,cfg["population_blocks"]))]
            block_prod = [_clipped_product_scores(x,z,XI) for x,z in blocks]
            signed = np.clip(y*X[:,1],-XI,XI)
            for tau in TAUS:
                scores = paired_rank_scores(X,y,tau)
                blocks_rank = [paired_rank_scores(x,z,tau) for x,z in blocks]
                for kind in K:
                    full = product if kind=="product" else scores[kind][0]
                    draws = np.stack(block_prod if kind=="product" else [b[kind][0] for b in blocks_rank])
                    se = draws.std(axis=0,ddof=1)/math.sqrt(len(blocks))
                    full_active = full[1:6].copy()
                    null_exact = design=="2B" and level==1 and kind=="product"
                    if null_exact:
                        full_active[0] = 0.
                    ranks = np.argsort(-full_active, kind="stable")+1
                    d = {"rank":1/N,"integrated":(2*max(tau,1-tau)+max(tau,1-tau)**2)/N,
                         "product":2*XI/N}[kind]
                    for eps in EPS:
                        from dpsqr.privacy import rho_from_eps_delta
                        rho = rho_from_eps_delta(.75*eps,DELTA/3)
                        b = d*math.sqrt(2*(S-1)/rho)
                        for j in range(1,7):
                            rows.append(dict(design=design,level=level,tau=tau,epsilon=eps,kind=kind,
                               variable=j,population_score=(full_active[j-1] if j<6 else 0.),
                               empirical_proxy=full[j],block_mcse_approx=se[j],
                               x1_product_signed_mean=signed.mean() if kind=="product" else None,
                               x1_product_signed_mcse=signed.std(ddof=1)/math.sqrt(len(y)) if kind=="product" else None,
                               marginal_q=np.quantile(y,tau),weakest=int(ranks[-1]),active_order=" ".join(map(str,ranks)),
                               population_gap=min(full_active),sensitivity=d,laplace_scale=b,
                               G=min(full_active)/b,G1=full_active[0]/b,seed=str(value)))
            print("population",design,level,flush=True)
    write_csv(HERE/"Population_Score_Diagnostics.csv",rows)


def score_all_quantiles(X, y):
    """Reuse one exact stable predictor order per column across quantiles.

    Continuous simulated slopes have no ties. Tied columns use the unchanged
    core implementation, including its tie-group and strict-threshold handling.
    """
    order_y = np.argsort(y, kind="stable")
    labels = np.broadcast_to(np.array(TAUS)[:,None], (len(TAUS), len(y))).copy()
    for i,tau in enumerate(TAUS):
        labels[i,order_y[:math.ceil(len(y)*tau)-1]] -= 1
    out = {tau: [np.empty(X.shape[1]),np.empty(X.shape[1])] for tau in TAUS}
    # The intercept is excluded from peeling. Compute its scores on core path.
    tied = [0]
    for j in range(1,X.shape[1]):
        order = np.argsort(X[:,j], kind="stable")
        sorted_x = X[order,j]
        if np.any(sorted_x[1:] == sorted_x[:-1]):
            tied.append(j)
            continue
        prefix = np.cumsum(labels[:,order],axis=1)
        for i,tau in enumerate(TAUS):
            out[tau][0][j] = np.max(np.abs(prefix[i]))/len(y)
            out[tau][1][j] = np.sum((np.r_[0.,prefix[i,:-1]]/len(y))**2)/len(y)
    for tau in TAUS:
        rank,integrated = rank_and_cqs_utilities(X[:,tied], y, tau)
        out[tau][0][tied],out[tau][1][tied] = rank,integrated
    return {tau: {"rank":(a,1/len(y)),
                  "integrated":(b,(2*max(tau,1-tau)+max(tau,1-tau)**2)/len(y))}
            for tau,(a,b) in out.items()}


def verify():
    x,y = simulate("2B",1,10000,65,131)
    x[:,4] = np.round(x[:,4])
    multi = score_all_quantiles(x,y)
    for tau in TAUS:
        ref = paired_rank_scores(x,y,tau)
        for kind in ("rank","integrated"):
            assert np.array_equal(ref[kind][0],multi[tau][kind][0])
            assert ref[kind][1] == multi[tau][kind][1]
    print("Shared sorting regression passed including ties",flush=True)


def run_task(task):
    design,level,rep = task["key"]
    value = seed(cfg["seed"],"pilot","train",design,level,rep)
    started = perf_counter()
    X,y = simulate(design,level,N,P,value)
    generation = perf_counter()-started
    t = perf_counter()
    product = screening_scores("product",X,y,.5)
    product_seconds = perf_counter()-t
    clipped = np.zeros(P-1)
    for start in range(1,P,256):
        end = min(P,start+256)
        clipped[start-1:end-1] = np.mean(np.abs(y[:,None]*X[:,start:end])>XI,axis=0)
    rows = []
    t = perf_counter()
    multi = score_all_quantiles(X,y)
    joint = perf_counter()-t
    for tau in TAUS:
        scores = multi[tau]
        scores["product"] = product
        for kind, (utility,d) in scores.items():
            inactive = np.partition(utility[6:],-7)[-7:]
            upper, seventh = float(inactive.max()),float(inactive.min())
            active = utility[1:6]
            ranks = [int(1+np.count_nonzero(utility[1:]>utility[j])
                         +np.count_nonzero(utility[1:j]==utility[j])) for j in range(1,6)]
            diag = dict(max_inactive=upper,seventh_inactive=seventh,minimum_active=float(active.min()),
                        weakest=int(active.argmin()+1),gap_max=float(active.min()-upper),
                        gap_seventh=float(active.min()-seventh),clip_all=float(clipped.mean()),
                        clip_active=float(clipped[:5].mean()))
            for j in range(1,6):
                diag.update({f"score_x{j}":float(utility[j]),f"rank_x{j}":ranks[j-1],
                             f"score_over_sensitivity_x{j}":float(utility[j]/d),
                             f"clip_x{j}":float(clipped[j-1])})
            for eps, private in itertools.product(EPS,[False,True]):
                stream = seed(cfg["seed"],"pilot","peeling",design,level,tau,eps,kind,private,rep)
                t = perf_counter()
                support,audit = ledger(kind,(utility,d),X,y,tau,eps,stream,private)
                peeling_seconds = perf_counter()-t
                chosen = np.isin(np.arange(1,6),support).astype(int)
                scale = audit["laplace_scale"]
                assert len(support)==S and support[0]==0 and audit["candidates"]==11999
                rows.append(dict(design=design,level=level,rep=rep,tau=tau,nominal_epsilon=eps,kind=kind,
                    private=private,train_seed=str(value),screen_seed=str(stream),selected=" ".join(map(str,support)),
                    coverage=int(chosen.all()),recall=float(chosen.mean()),
                    **{f"x{i+1}":int(hit) for i,hit in enumerate(chosen)}, **diag,
                    gap_max_over_b=diag["gap_max"]/scale if scale else None,
                    gap_seventh_over_b=diag["gap_seventh"]/scale if scale else None,
                    x1_over_b=float(active[0]/scale) if scale else None,
                    generation_seconds=generation,score_seconds=product_seconds if kind=="product" else joint/(2*len(TAUS)),
                    joint_sort_seconds=joint,peeling_seconds=peeling_seconds,**audit))
    return dict(rows=rows,identity=IDENTITY,seconds=perf_counter()-started,rss=memory_peak())


def pilot():
    if not (HERE/"Population_Score_Diagnostics.csv").exists():
        raise SystemExit("Population diagnostics must finish first")
    keys = [(design,level,rep) for design,levels in cfg["designs"].items()
            for level in levels for rep in range(cfg["repeats"])]
    tasks = [dict(key=key) for key in keys]
    def path(task):
        return HERE/"checkpoints"/("-".join(map(str,task["key"]))+".json")
    def save(task,result):
        atomic_json(path(task),result)
        print(task["key"],f"{result['seconds']:.2f}s",f"RSS {result['rss']/2**30:.2f}GiB",flush=True)
    pending = []
    for task in tasks:
        if path(task).exists():
            record = json.loads(path(task).read_text())
            if record["identity"]!=IDENTITY or len(record["rows"])!=36:
                raise ValueError(f"Checkpoint mismatch: {path(task)}")
        else:
            pending.append(task)
    verify()
    for task in pending:
        save(task,run_task(task))
    out = []
    for task in tasks:
        record = json.loads(path(task).read_text())
        out.extend(dict(row,batch_seconds=record["seconds"],worker_peak_rss=record["rss"])
                   for row in record["rows"])
    assert len(out)==2160
    write_csv(HERE/"raw_results"/"screening_replicates.csv",out)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        print("PID",os.getpid(),"phase",args.phase,"identity",IDENTITY,"pools",threadpool_info(),flush=True)
        {"population":population,"pilot":pilot}[args.phase]()
