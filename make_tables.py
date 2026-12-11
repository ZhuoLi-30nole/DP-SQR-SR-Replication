"""Recompute numerical summaries from the archived individual-fit records."""
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
if __name__=="__main__":
    dest=ROOT/"outputs/tables"
    dest.mkdir(parents=True,exist_ok=True)
    for f in (ROOT/"review_data/raw").rglob("raw.csv"):
        x=pd.read_csv(f)
        keys=[c for c in ("n","p","s","rho","tau","epsilon","noise","distribution","initial_hits","method") if c in x]
        metrics=[c for c in ("l2_error","excess_ql","recall","coverage","support_coverage","clip_fraction") if c in x]
        if keys and metrics:
            g=x.groupby(keys,dropna=False)[metrics].agg(["mean","count","std"])
            for m in metrics:g[(m,"mcse")]=g[(m,"std")]/np.sqrt(g[(m,"count")])
            g.to_csv(dest/("_".join(f.parent.relative_to(ROOT/"review_data/raw").parts)+".csv"))
    x=pd.read_csv(ROOT/"review_data/experiment2/raw_results/screening_replicates.csv")
    keys=["design","level","tau","epsilon","kind","private"]
    metrics=["coverage","recall","x1","x2","x3","x4","x5","scale_mean","scale_any","scale_both"]
    g=x.groupby(keys)[metrics].agg(["mean","count","std"])
    for m in metrics:g[(m,"mcse")]=g[(m,"std")]/np.sqrt(g[(m,"count")])
    g.to_csv(dest/"screening.csv")
    for dataset in ("housing","crime"):
        x=pd.read_csv(ROOT/f"paper_results/plot_sources/real_{dataset}_quantile_grid_source.csv.gz")
        g=x.groupby(["n_train","tau","epsilon","method"],dropna=False).ql_tau.agg(["mean","count","std"])
        g["mcse"]=g["std"]/np.sqrt(g["count"])
        g.to_csv(dest/f"real_{dataset}.csv")
    paired=[]
    for dataset,n,eps,m1,m2 in [
        ("housing",8000,.3,"sqr_gd","tran_opm"),
        ("housing",16000,.9,"sqr_gd","tran_opm"),
        ("housing",16000,.9,"sqr_gd","sqr_gd_np"),
        ("crime",1520,.9,"sqr_sr","sqr_sr_np"),
        ("crime",1520,.9,"sqr_iht","sqr_iht_np"),
        ("crime",1520,.9,"sqr_sr","sqr_iht")]:
        x=pd.read_csv(ROOT/f"paper_results/plot_sources/real_{dataset}_quantile_grid_source.csv.gz")
        x=x[(x.n_train==n)&(x.tau==.5)]
        def series(method):
            g=x[x.method==method]
            if not method.endswith("_np"): g=g[np.isclose(g.epsilon,eps)]
            assert g.rep.nunique()==len(g)==300
            return g.set_index("rep").ql_tau.sort_index()
        a,b=series(m1),series(m2)
        assert a.index.equals(b.index)
        d=a-b
        paired.append(dict(dataset=dataset,n_train=n,epsilon=eps,method=m1,reference=m2,mean=d.mean(),mcse=d.std(ddof=1)/np.sqrt(len(d))))
    pd.DataFrame(paired).to_csv(dest/"paired_real.csv",index=False)
    c=pd.read_json(ROOT/"review_data/calibration/paired_audited_replicates.jsonl",lines=True)
    const=pd.read_csv(ROOT/"review_data/calibration/theory_constants.csv").set_index("s")
    rows=[]
    for s,g in c.groupby("s"):
        b=const.loc[s]
        hit=g.coverage.astype(bool)&g.entered_step.le(b.entry_upper)&g.stayed_in_local_ball.astype(bool)&g.l2_error.le(b.error_upper)
        rows.append(dict(s=s,replications=len(g),coverage=g.coverage.mean(),joint_count=hit.sum(),error_mean=g.l2_error.mean(),clip_mean=g.clip_fraction.mean(),entry_median=g.entered_step.median(),entry_upper=b.entry_upper,error_upper=b.error_upper))
    pd.DataFrame(rows).to_csv(dest/"calibration.csv",index=False)
    print("Numerical summaries written to",dest)
