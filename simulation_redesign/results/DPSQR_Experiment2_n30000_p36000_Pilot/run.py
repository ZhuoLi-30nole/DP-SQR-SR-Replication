"""Fixed-ratio pilot with exact replay of the original generators by column."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import hashlib
from itertools import product
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import runpy
import sys
from time import perf_counter

H=Path(__file__).resolve().parent
R=H.parents[2]
A=H.parent/"DPSQR_Experiment2_QuantileSpecific_Pilot"
B=H.parent/"DPSQR_Experiment2_Redesign_Pilot"

def load(path):
    argv=sys.argv
    sys.argv=[str(path),"population","--project-root",str(R)]
    try:
        return runpy.run_path(str(path))
    finally:
        sys.argv=argv

old_a=load(A/"run_pilot.py")
old_b=old_a["old"]
import numpy as np
import psutil
from threadpoolctl import threadpool_limits
from dpsqr.initialization import _clipped_product_scores
from simulation_redesign.fit import screen

C=json.loads((H/"configs/pilot.json").read_text())
MODE=os.environ.get("DPSQR_SCREEN_MODE","pilot")
OUT=Path(os.environ.get("DPSQR_SCREEN_OUTPUT",str(H/"runs"/MODE))).resolve()
if MODE=="formal":
    C["root_seed"]=202612130041
C["repeats"]={"quick":1,"pilot":10,"formal":300}[MODE]
N,P,S=(C[k] for k in ("n","p","s"))
T,E,K=C["tau"],C["epsilon"],old_b["K"]
seed,write,atomic=(old_b[k] for k in ("seed","write_csv","atomic_json"))
CBS=C["block_cols"]
D=math.sqrt(3)
XI=math.sqrt(math.log(N*P))
sources=[H/"run.py",H/"configs/pilot.json",A/"run_pilot.py",A/"configs/pilot.json",*old_b["SOURCE"]]
ident=hashlib.sha256(b"".join(p.read_bytes() for p in sources)+json.dumps(C,sort_keys=True).encode()).hexdigest()

def privacy(kind,tau,eps,n,p):
    c=max(tau,1-tau)
    xi=math.sqrt(math.log(n*p))
    ds=n**(-C["delta_exponent"])/C["screen_delta_divisor"]
    es=eps*C["screen_fraction"]
    log=math.log(1/ds)
    rho=(math.sqrt(log+es)-math.sqrt(log))**2
    sensitivity={"rank":1/n,"integrated":(2*c+c*c)/n,"product":2*xi/n}[kind]
    return dict(epsilon_screen=es,delta_screen=ds,xi=xi,rho=rho,sensitivity=sensitivity,
                laplace_scale=sensitivity*math.sqrt(22/rho))

def peel(kind,u,tau,eps,value,private,n,p):
    b=privacy(kind,tau,eps,n,p)
    # The existing screen adapter reads only shape when utilities are prepared.
    # A broadcast view conveys the design shape without allocating the matrix.
    shape_view=np.broadcast_to(0.,(n,p))
    return screen(kind,shape_view,None,dict(intercept=True,s=S,tau=tau),
                  (b["epsilon_screen"],b["delta_screen"]),np.random.default_rng(value),private,
                  common=True,prepared=(u,b["sensitivity"]))

def response(design,level,n,p,value):
    first=np.random.default_rng(value)
    x=np.asfortranarray(first.uniform(-D,D,size=(5,n)).T)
    errors=np.random.default_rng(value)
    assert type(errors.bit_generator).__name__=="PCG64"
    errors.bit_generator.advance(n*(p-1))
    if design=="2A":
        scale=2+level*(x[:,3]+x[:,4])/D
        assert scale.min()>0
        y=x[:,:3]@np.ones(3)+scale*errors.normal(0,1,n)
    else:
        col=x[:,0]
        x[:,1]=-level*col+(col*col-1)+errors.normal(0,.5,n)
        y=1+x@np.array([1,1,1,1,.8])+errors.normal(0,1,n)
    return x,y

def blocks(n,p,value,x):
    rng=np.random.default_rng(value)
    for j in range(1,p,CBS):
        z=rng.uniform(-D,D,size=(min(CBS,p-j),n))
        if j==1:
            z[:5]=x.T
        yield j,z

def block_scores(z,y,labels):
    """Stable orders shared across taus, exact finite-sample core reductions."""
    order=np.argsort(z,axis=1,kind="stable")
    sorted_z=np.take_along_axis(z,order,axis=1)
    ties=np.any(sorted_z[:,1:]==sorted_z[:,:-1],axis=1)
    ans={}
    for tau,lab in labels.items():
        prefix=np.empty((len(z),len(y)),dtype=float)
        np.cumsum(lab[order],axis=1,out=prefix)
        rank=np.max(np.abs(prefix),axis=1)/len(y)
        aligned=np.zeros_like(prefix)
        np.divide(prefix[:,:-1],len(y),out=aligned[:,1:])
        np.square(aligned,out=aligned)
        integ=np.sum(aligned,axis=1)/len(y)
        if ties.any():
            core=old_b["paired_rank_scores"](z[ties].T,y,tau)
            rank[ties]=core["rank"][0]
            integ[ties]=core["integrated"][0]
        ans[tau]=(rank,integ)
    return ans

def scores(design,level,n,p,value):
    x,y=response(design,level,n,p,value)
    assert np.isfinite(y).all()
    order=np.argsort(y,kind="stable")
    labels={}
    for tau in T:
        l=np.full(n,tau)
        l[order[:math.ceil(n*tau)-1]]-=1
        labels[tau]=l
    u={tau:{k:np.empty(p) for k in K} for tau in T}
    xi=math.sqrt(math.log(n*p))
    ones=np.ones((n,1))
    for tau in T:
        core=old_b["paired_rank_scores"](ones,y,tau)
        for kind in ("rank","integrated"):
            u[tau][kind][0]=core[kind][0][0]
    prod_u=np.empty(p)
    prod_u[0]=_clipped_product_scores(ones,y,xi)[0]
    sort_seconds=prod_seconds=0.
    for j,z in blocks(n,p,value,x):
        sl=slice(j,j+len(z))
        clock=perf_counter()
        ss=block_scores(z,y,labels)
        sort_seconds+=perf_counter()-clock
        for tau,(rank,integ) in ss.items():
            u[tau]["rank"][sl]=rank
            u[tau]["integrated"][sl]=integ
        t=perf_counter()
        prod_u[sl]=_clipped_product_scores(z.T,y,xi)
        prod_seconds+=perf_counter()-t
    for tau in T:
        u[tau]["product"]=prod_u
    return x,y,u,sort_seconds,prod_seconds

def verify():
    rng=np.random.default_rng(812)
    x=np.round(rng.normal(size=(7,211)),1)
    y=np.round(rng.normal(size=211),2)
    order=np.argsort(y,kind="stable")
    labels={}
    for tau in T:
        l=np.full(len(y),tau)
        l[order[:math.ceil(len(y)*tau)-1]]-=1
        labels[tau]=l
    out=block_scores(x,y,labels)
    for tau in T:
        ref=old_b["paired_rank_scores"](x.T,y,tau)
        for i,kind in enumerate(("rank","integrated")):
            np.testing.assert_array_equal(out[tau][i],ref[kind][0])
    # Real n, small replay fidelity arrays only. No additional experimental setting.
    for design,level in (("2A",.8),("2B",1)):
        n,p,value=N,137,77431
        X,y0=(old_a["data"](level,n,p,value) if design=="2A"
              else old_b["simulate"]("2B",level,n,p,value))
        x,y,u,_,_=scores(design,level,n,p,value)
        np.testing.assert_array_equal(X[:,1:],np.concatenate([z.T for _,z in blocks(n,p,value,x)],axis=1))
        np.testing.assert_array_equal(y,y0)
        for tau in T:
            exact=old_b["score_all_quantiles"](X,y0)[tau]
            for kind in K:
                ref=exact[kind][0] if kind in exact else _clipped_product_scores(X,y0,math.sqrt(math.log(n*p)))
                np.testing.assert_array_equal(u[tau][kind],ref)
                for eps in E:
                    s,led=peel(kind,u[tau][kind],tau,eps,745,True,n,p)
                    f=privacy(kind,tau,eps,n,p)
                    for k in ("sensitivity","rho","laplace_scale"):
                        assert math.isclose(led[k],f[k],rel_tol=3e-13)
                    np.testing.assert_array_equal(s,peel(kind,ref,tau,eps,745,True,n,p)[0])
    # Full-size privacy preflight with prepared vectors, independent arithmetic.
    out=[]
    for tau,eps,kind in product(T,E,K):
        old=privacy(kind,tau,eps,10000,12000)
        new=privacy(kind,tau,eps,N,P)
        _,led=peel(kind,np.zeros(P),tau,eps,587,True,N,P)
        for k in ("sensitivity","rho","laplace_scale"):
            assert math.isclose(new[k],led[k],rel_tol=3e-13)
        assert (led["candidates"],led["rounds"])==(35999,11)
        out.append(dict(tau=tau,epsilon=eps,kind=kind,**{"old_"+k:v for k,v in old.items()},
                        **{"new_"+k:v for k,v in new.items()},
                        scale_reduction=1-new["laplace_scale"]/old["laplace_scale"]))
    write(OUT/"Screening_Privacy_Accounting.csv",out)
    print("Exact replay and score/peeling equivalence passed, including ties",flush=True)

def pilot_task(task):
    with threadpool_limits(limits=1),np.errstate(over="raise",invalid="raise",divide="raise"):
        design,level,rep=task
        name=f"{design}-{level}-{rep:02}.json"
        path=OUT/"checkpoints"/name
        if path.exists():
            r=json.loads(path.read_text())
            assert r["identity"]==ident and (r["design"],r["level"],r["rep"])==task and len(r["rows"])==36
            return name,r["seconds"],r["rss"]
        start=perf_counter()
        value=seed(C["root_seed"],"large","train",*task)
        _,_,u,sort_time,prod_time=scores(design,level,N,P,value)
        rows=[]
        for tau in T:
            k=3 if design=="2A" and tau==.5 else 5
            nth=S-k
            for kind,values in u[tau].items():
                null=values[k+1:]
                cut=float(np.partition(null,-nth)[-nth])
                weakest=int(np.argmin(values[1:k+1])+1)
                gap=float(values[weakest]-cut)
                ranks={f"rank_x{j}":int(1+np.count_nonzero(values[1:]>values[j])
                       +np.count_nonzero(values[1:j]==values[j])) for j in range(1,6)}
                for eps,private in product(E,(False,True)):
                    stream=seed(C["root_seed"],"large","peel",*task,tau,eps,kind,private)
                    support,led=peel(kind,values,tau,eps,stream,private,N,P)
                    b=led["laplace_scale"]
                    assert len(set(support))==S and support[0]==0
                    h=np.isin(np.arange(1,6),support)
                    rows.append(dict(design=design,level=level,rep=rep,tau=tau,epsilon=eps,kind=kind,private=private,
                        train_seed=str(value),screen_seed=str(stream),support=" ".join(map(str,support)),active_count=k,
                        null_order=nth,coverage=int(h[:k].all()),recall=float(h[:k].mean()),
                        scale_both=int(h[3:].all()),scale_any=int(h[3:].any()),scale_mean=float(h[3:].mean()),
                        location_coverage=int(h[:3].all()),weakest_active=weakest,minimum_active=float(values[weakest]),
                        max_inactive=float(null.max()),capacity_inactive=cut,gap_capacity=gap,
                        gap_capacity_over_b=gap/b if b else None,minimum_active_over_b=float(values[weakest]/b) if b else None,
                        **{f"x{j}":int(h[j-1]) for j in range(1,6)},
                        **{f"score_x{j}":float(values[j]) for j in range(1,6)},**ranks,
                        **{f"x{j}_over_b":float(values[j]/b) if b else None for j in range(1,6)},
                        **{f"x{j}_capacity_gap_over_b":float((values[j]-cut)/b) if b else None for j in (4,5)},
                        **{k:led[k] for k in ("sensitivity","rho","laplace_scale","rounds","candidates")},
                        epsilon_screen=led["epsilon"],delta_screen=led["delta"]))
        seconds=perf_counter()-start
        rss=old_b["memory_peak"]()
        atomic(path,dict(design=design,level=level,rep=rep,rows=rows,identity=ident,
                         seconds=seconds,rss=rss,sort_seconds=sort_time,product_seconds=prod_time))
        return name,seconds,rss

def population():
    import csv
    rows=[]
    for design,source in [("2A",A),("2B",B)]:
        prior=list(csv.DictReader((source/"Population_Score_Diagnostics.csv").open()))
        cache={}
        for r in prior:
            if design=="2B" and r["design"]!="2B":
                continue
            level=float(r["a" if design=="2A" else "level"])
            tau,eps=float(r["tau"]),float(r["epsilon"])
            j,kind=int(r["variable"]),r["kind"]
            if kind=="product" and level not in cache:
                fn=old_a["data"] if design=="2A" else old_b["simulate"]
                args=(level,1000000,7,int(r["seed"]))
                x,y=fn(*args) if design=="2A" else fn(design,*args)
                prod=_clipped_product_scores(x,y,XI)
                block=np.stack([_clipped_product_scores(xx,yy,XI) for xx,yy in
                                zip(np.array_split(x,4),np.array_split(y,4))])
                cache[level]=(prod,block.std(axis=0,ddof=1)/2)
            est=float(r["population_score"])
            proxy=float(r["empirical_proxy"])
            se=float(r["block_mcse_approx"])
            if kind=="product":
                proxy,se=(float(v[j]) for v in cache[level])
                exact_zero=j==6 or (design=="2A" and j in (4,5)) or (design=="2B" and level==1 and j==1)
                est=0. if exact_zero else proxy
            oldb=float(r["laplace_scale"])
            newb=privacy(kind,tau,eps,N,P)["laplace_scale"]
            rows.append(dict(design=design,level=level,tau=tau,epsilon=eps,kind=kind,variable=j,
                             true_active=j<=(3 if design=="2A" and tau==.5 else 5),
                             old_score=float(r["population_score"]),new_score=est,new_empirical_proxy=proxy,
                             new_block_mcse=se,old_b=oldb,new_b=newb,old_score_over_b=float(r["population_score"])/oldb,
                             new_score_over_b=est/newb,population_seed=r["seed"]))
    groups={}
    for r in rows:
        key=tuple(r[x] for x in ("design","level","tau","epsilon","kind"))
        groups.setdefault(key,[]).append(r)
    for group in groups.values():
        for tag in ("old","new"):
            a=[r for r in group if r["true_active"]]
            weak=min(r[tag+"_score"] for r in a)
            for r in group:
                r[tag+"_gap"]=weak
                r[tag+"_gap_over_b"]=weak/r[tag+"_b"]
                r[tag+"_weakest"]=" ".join(str(t["variable"]) for t in a if t[tag+"_score"]==weak)
    write(OUT/"Population_Score_Diagnostics.csv",rows)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--workers",type=int,default=1)
    ap.add_argument("--verify-only",action="store_true")
    a=ap.parse_args()
    assert a.workers>=1
    for d in (OUT,OUT/"raw_results",OUT/"checkpoints"): d.mkdir(parents=True,exist_ok=True)
    mem=psutil.virtual_memory()
    atomic(OUT/"Execution_Environment.json",dict(total_bytes=mem.total,available_bytes=mem.available,
              cpu_count=psutil.cpu_count(),workers=a.workers,blas_threads=1,python=sys.version,identity=ident))
    with threadpool_limits(limits=1),np.errstate(over="raise",invalid="raise",divide="raise"):
        verify()
        if a.verify_only: return
        population()
    print("Privacy and population preflight complete",flush=True)
    jobs=[(d,l,r) for d,levels in (("2A",C["a"]),("2B",C["lambda"])) for l in levels for r in range(C["repeats"])]
    start=perf_counter()
    with ProcessPoolExecutor(max_workers=a.workers,mp_context=mp.get_context("spawn")) as pool:
        futures=[pool.submit(pilot_task,t) for t in jobs]
        for f in as_completed(futures):
            name,duration,rss=f.result()
            print(name,f"{duration:.2f}s",f"RSS={rss/2**20:.1f}MiB",flush=True)
    rows,times=[],[]
    for d,l,r in jobs:
        p=OUT/"checkpoints"/f"{d}-{l}-{r:02}.json"
        checkpoint=json.loads(p.read_text())
        rows.extend(checkpoint["rows"])
        times.append({k:checkpoint[k] for k in ("design","level","rep","seconds","rss","sort_seconds","product_seconds")})
    assert len(rows)==36*len(jobs) and len(times)==len(jobs)
    write(OUT/"raw_results/screening_replicates.csv",rows)
    write(OUT/"Timing_And_Memory_Report.csv",times)
    atomic(OUT/"execution_complete.json",dict(wall_seconds=perf_counter()-start,workers=a.workers))
    print(f"Complete: {len(jobs)} independent data batches, {len(rows)} method rows",flush=True)

if __name__=="__main__":
    main()
