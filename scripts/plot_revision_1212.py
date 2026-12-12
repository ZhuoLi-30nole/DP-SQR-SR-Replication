"""Rebuild the revised screening figure, real-data figure and full numerical tables.
Run from any directory: python scripts/plot_revision_1212.py
Inputs are unchanged archived replicate records; no model fitting is performed.
"""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
P=Path(__file__).resolve().parents[1]
parser = ArgumentParser(description=__doc__)
parser.add_argument("--real-data", type=Path, default=P / "review_data" / "real_data",
                    help="directory containing the archived public-benchmark fit records")
parser.add_argument("--output-root", type=Path, default=P,
                    help="root for the generated figures, tables, and summaries")
args = parser.parse_args()
F = args.output_root / "figures"
R = args.output_root / "review_data"
T = args.output_root / "numerical_tables"
for directory in (F, R / "real_data", T):
    directory.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["DejaVu Sans"],
    "mathtext.fontset":"stix","font.size":10,"axes.labelsize":10,
    "axes.titlesize":10,"axes.spines.top":False,"axes.spines.right":False,
    "axes.linewidth":.85,"xtick.major.width":.8,"ytick.major.width":.8,
    "xtick.major.size":3.5,"ytick.major.size":3.5,"pdf.fonttype":42,
    "lines.linewidth":1.6,"legend.fontsize":8.8,"axes.labelcolor":"#202020",
    "xtick.color":"#202020","ytick.color":"#202020"})
def style(ax,i):
    ax.set_axisbelow(True)
    ax.grid(axis="y",color="#DCDCDC",lw=.65)
    ax.spines[["left","bottom"]].set_color("#303030")
    ax.text(-.13,1.05,chr(97+i),transform=ax.transAxes,weight="bold",fontsize=11,va="bottom")
S=pd.read_csv(P / "review_data" / "screening_replicates.csv")
assert not S.duplicated(["design","level","tau","epsilon","kind","private","rep"]).any()
assert S.groupby(["design","level","tau","epsilon","kind","private"]).size().eq(10).all()
S=S[S.private & (S.design=="2B")]
G=S.groupby(["level","epsilon","tau","kind"]).coverage.mean()
assert len(G)==54
methods=[("rank","Rank supremum","#17649B","o","-"),
         ("product","Clipped product","#A83E78","s","--"),
         ("integrated","Integrated squared","#087F70","^",":")]
fig,axs=plt.subplots(2,3,figsize=(7.5,4.65),sharey=True)
taus=np.array([.25,.5,.75])
for i,eps in enumerate([.5,1]):
    for j,lam in enumerate([0,.5,1]):
        ax=axs[i,j]
        for k,(m,label,c,marker,ls) in enumerate(methods):
            y=[G.loc[(lam,eps,t,m)] for t in taus]
            ax.plot(taus+(k-1)*.029,y,marker=marker,ls=ls,color=c,
                mfc=c if k==0 else "white",mew=1.15,ms=4.5,clip_on=False)
        ax.set_title(rf"$\lambda={lam:g}$  |  $\epsilon={eps:g}$",pad=9)
        ax.set_xticks(taus,["0.25","0.50","0.75"])
        ax.set_yticks([0,.25,.5,.75,1]);ax.set_ylim(0,1)
        ax.set_xlim(.165,.835)
        ax.set_xlabel(r"Quantile level $\tau$")
        if j==0:ax.set_ylabel("Full coverage rate")
        style(ax,3*i+j)
fig.legend([Line2D([0],[0],color=c,marker=ma,ls=ls,mfc=c if m=="rank" else "white") for m,l,c,ma,ls in methods],
    [l for m,l,c,ma,ls in methods],loc="lower center",ncol=3,frameon=False)
fig.subplots_adjust(left=.115,right=.975,top=.92,bottom=.18,hspace=.76,wspace=.27)
fig.savefig(F/"screening_nonmonotone.pdf");plt.close(fig)
# Save direct plotting summaries alongside the source data
G.rename("full_coverage_rate").reset_index().to_csv(R/"screening_nonmonotone_figure_summary.csv",index=False)

def load(name):
    d=pd.read_csv(args.real_data / f"{name}_quantile_grid_source.csv.gz")
    d["budget"]=d.epsilon.fillna(-1)
    assert d.status.eq("ok").all() and d.ql_tau.notna().all()
    assert not d.duplicated(["n_train","tau","budget","method","rep"]).any()
    assert d.groupby(["n_train","tau","rep"]).data_key.nunique().eq(1).all()
    g=d.groupby(["n_train","tau","budget","method"]).ql_tau.agg(mean="mean",se="sem",count="size")
    assert g["count"].eq(300).all()
    return d,g
crime,cg=load("real_crime")
house,hg=load("real_housing")
cg.reset_index().to_csv(R/"real_data"/"crime_loss_summary.csv",index=False)
hg.reset_index().to_csv(R/"real_data"/"housing_loss_summary.csv",index=False)
styles=[
("sqr_sr","DP-SQR-SR","#17649B","o","-"),
("sqr_iht","DP-SQR-IHT","#A83E78","s","--"),
("huber_iht","DP-Huber-IHT","#087F70","^","-."),
("sqr_sr_np","Nonprivate SR","#555555","", "--"),
("sqr_iht_np","Nonprivate IHT","#9B9B9B","",":")]
fig,axs=plt.subplots(2,3,figsize=(7.6,5.05),sharey="row")
budgets=np.array([.3,.5,.9])
ns=sorted(crime.n_train.unique())
for i,n in enumerate([ns[0],ns[-1]]):
    yy=cg.loc[n];upper=(yy["mean"]+yy["se"]).max()
    top=np.ceil(upper/200)*200
    for j,t in enumerate(taus):
        ax=axs[i,j]
        private_methods = [m for m, *_ in styles if (n,t,.3,m) in cg.index]
        for k,(m,label,c,marker,ls) in enumerate(styles):
            if m.endswith("_np"):
                row=cg.loc[(n,t,-1,m)]
                ax.axhline(row["mean"],c=c,ls=ls,lw=1.5,zorder=1)
                ax.fill_between([.26,.94],row["mean"]-row["se"],row["mean"]+row["se"],color=c,alpha=.13,lw=0)
            elif m in private_methods:
                y=cg.loc[[(n,t,e,m) for e in budgets]]
                offset = private_methods.index(m) - (len(private_methods) - 1) / 2
                xx=budgets+offset*.011
                ax.errorbar(xx,y["mean"],yerr=y["se"],color=c,marker=marker,
                    ls=ls,ms=4.5,mfc=c if k==0 else "white",mew=1,
                    capsize=2,elinewidth=.9,zorder=3)
        ax.set_title(rf"$n={n:,}$  |  $\tau={t:g}$",pad=9)
        ax.set_xlabel(r"Privacy budget $\epsilon$")
        ax.set_xticks(budgets,["0.3","0.5","0.9"]);ax.set_xlim(.24,.96)
        ax.set_ylim(0,top);ax.yaxis.set_major_locator(MultipleLocator(400 if top>1200 else 250))
        if j==0:ax.set_ylabel("Mean test check loss")
        style(ax,3*i+j)
fig.legend([Line2D([0],[0],color=c,marker=ma,ls=ls,mfc=c if m=="sqr_sr" else "white") for m,l,c,ma,ls in styles],
    [l for m,l,c,ma,ls in styles],loc="lower center",ncol=3,frameon=False,columnspacing=1.5)
fig.subplots_adjust(left=.135,right=.98,top=.93,bottom=.22,hspace=.73,wspace=.25)
fig.savefig(F/"real_crime_loss.pdf");plt.close(fig)
# Complete numeric grid in compact tables, nonprivate results shown once per size.
def make_tables():
    settings=[("crime",cg,ns,["sqr_sr","sqr_iht","huber_iht","sqr_sr_np","sqr_iht_np"],
       ["SR","IHT","Huber","NP-SR","NP-IHT"],1,"Communities and Crime"),
      ("housing",hg,sorted(house.n_train.unique()),["sqr_gd","tran_dpsgd","tran_opm","huber_gd","sqr_gd_np"],
       ["GD","DP-SGD","OPM","Huber","NP-GD"],5,"California housing")]
    text=[]
    for name,g,nn,ms,labels,digits,title in settings:
        for t in taus:
            valid=[k for k,m in enumerate(ms) if m in g.xs(t,level="tau").index.get_level_values("method")]
            header=[labels[k] for k in valid]
            ncol=len(valid)
            caption=rf"{title}: mean test check loss at $\tau={t:g}$ (Monte Carlo SE in parentheses), from 300 paired splits per configuration. NP denotes nonprivate; NP results are shown once per sample size."
            if name=="crime":caption+=" Loss is measured in violent crimes per 100,000 residents."
            else:caption+=" Loss is measured on the log house-value scale. DP-SGD and OPM denote the adapted methods."
            lines=[r"\begin{table}[!htbp]\centering\small\journaltablestyle\renewcommand{\baselinestretch}{1}\selectfont\renewcommand{\arraystretch}{1.10}\setlength{\tabcolsep}{2pt}",
                r"\caption{"+caption+"}"+rf"\label{{tab:{name}-full-{int(t*100)}}}",
                r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}rr"+("r"*ncol)+r"@{}}",r"\toprule",
                r"$n_{\mathrm{train}}$ & $\epsilon$ & "+" & ".join(header)+r"\\",r"\midrule"]
            for n in nn:
                for ii,e in enumerate(budgets):
                    vals=[]
                    for k in valid:
                        m=ms[k]
                        if m.endswith("_np") and ii>0:vals.append("--");continue
                        row=g.loc[(n,t,-1 if m.endswith("_np") else e,m)]
                        if name=="housing":
                            vals.append(r"\shortstack[r]{"+f'{row["mean"]:.{digits}f}'+r"\\"+f'({row["se"]:.{digits}f})'+"}")
                        else:
                            vals.append(f'{row["mean"]:.{digits}f} ({row["se"]:.{digits}f})')
                    lines.append(f"{n if ii==0 else ''} & {e:g} & "+" & ".join(vals)+r"\\")
            lines+= [r"\bottomrule",r"\end{tabular*}",r"\end{table}"]
            text.extend(lines)
    return "\n".join(text)+"\n"
(T / "real_data_full.tex").write_text(make_tables())

# Paired differences against the proposed method, on the identical split.
for name,d,base in [("crime",crime,"sqr_sr"),("housing",house,"sqr_gd")]:
    rows=[]
    for (n,t,e),private in d[d.budget>0].groupby(["n_train","tau","budget"]):
        ref=private[private.method==base].set_index(["rep","data_key"]).ql_tau
        nonprivate=d[(d.n_train==n)&(d.tau==t)&(d.budget==-1)]
        for m,grp in pd.concat([private,nonprivate]).groupby("method"):
            if m==base:continue
            other=grp.set_index(["rep","data_key"]).ql_tau
            assert len(ref)==len(other)==300 and set(ref.index)==set(other.index)
            delta=ref-other
            rows.append(dict(n_train=n,tau=t,epsilon=e,first=base,reference=m,
                             mean_difference=delta.mean(),mcse=delta.sem(),pairs=len(delta)))
    pd.DataFrame(rows).to_csv(R/"real_data"/(name+"_paired_loss_differences.csv"),index=False)
