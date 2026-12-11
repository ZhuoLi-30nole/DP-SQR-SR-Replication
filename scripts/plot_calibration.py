"""Plot the archived paired continuous-calibration trajectories."""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
if __name__=="__main__":
    df=pd.read_json(ROOT/"review_data/calibration/paired_audited_replicates.jsonl",lines=True)
    fig,axes=plt.subplots(1,2,figsize=(7.2,2.9),sharey=True)
    for ax,(s,g) in zip(axes,df.groupby("s")):
        values=np.array(g.l2_trajectory.tolist())
        for row in values: ax.plot(row,color="#17649B",alpha=.21,lw=.8)
        ax.plot(values.mean(axis=0),color="#17649B",lw=1.9,label="Mean")
        ax.set(xlabel="Iteration",title=rf"$s={s}$")
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",color="#e4e4e4",lw=.6)
    axes[0].set_ylabel(r"Parameter $\ell_2$ error")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",frameon=False)
    fig.subplots_adjust(bottom=.28,wspace=.22)
    (ROOT/"figures").mkdir(exist_ok=True)
    fig.savefig(ROOT/"figures/calibration_trajectories.pdf",bbox_inches="tight")
