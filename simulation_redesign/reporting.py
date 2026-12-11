"""Build tables and plot sources from the same paired checkpoint rows."""
import json

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from dpsqr.study import json_value


METRICS = ("l2_error", "squared_error", "excess_ql", "coverage", "recall",
           "initial_coverage", "initial_recall", "initial_omission_sq_error",
           "omission_sq_error", "selected_sq_error", "stress_signal_selected",
           "weakest_rank", "weakest_rank_score", "n_losses", "n_recoveries",
           "seconds", "clipped_rows")


def statistics(values):
    count = len(values)
    mean = float(np.mean(values)) if count else None
    sd = float(np.std(values, ddof=1)) if count > 1 else None
    mcse = sd/np.sqrt(count) if sd is not None else None
    return dict(count=count, mean=mean, sd=sd, mcse=mcse,
                lower=mean-1.96*mcse if mcse is not None else None,
                upper=mean+1.96*mcse if mcse is not None else None)


def paired_pairs(names):
    for first, second in (
        ("sr", "iht"), ("sr_np", "iht_np"), ("shared_sr", "shared_iht"),
        ("sr", "oracle_matched"), ("oracle_matched", "oracle_full"),
        ("rank_private", "integrated_private"), ("rank_private", "product_private"),
        ("rank_refit", "integrated_refit"), ("rank_refit", "product_refit"),
        ("K=1", "K=0"), ("K=3", "K=0"), ("K=T", "K=0"),
    ):
        if first in names and second in names:
            yield first, second


def summarize(rows, out, *, figures=True):
    flattened = []
    active, trajectories, changes = [], [], []
    for row in rows:
        item = row.copy()
        for key in ("trajectory", "support_events"):
            item.pop(key, None)
        for key, value in item.items():
            if isinstance(value, (dict, list, tuple)):
                item[key] = json.dumps(value, default=json_value)
        for stage in row.get("privacy", {}).get("stages", []):
            if "clipped_rows" in stage:
                item["clipped_rows"] = stage["clipped_rows"]
        flattened.append(item)
        index = {key: row[key] for key in ("scenario_id", "rep_id", "method")}
        for name, selected in row.get("active_selected", {}).items():
            active.append(dict(index, variable=int(name), selected=selected,
                               rank=row.get("active_ranks", {}).get(name)))
        trajectories.extend(dict(index, **state) for state in row.get("trajectory", []))
        changes.extend(dict(index, **event) for event in row.get("support_events", []))
    frame = pd.DataFrame(flattened)
    frame.to_csv(out/"raw.csv", index=False)
    if active:
        pd.DataFrame(active).to_csv(out/"active_variables.csv", index=False)
        pd.DataFrame(active).groupby(["scenario_id", "method", "variable"]).agg(
            selections=("selected", "sum"), n=("selected", "size"),
            selection_rate=("selected", "mean"), mean_rank=("rank", "mean")
        ).to_csv(out/"active_summary.csv")
    if trajectories:
        trace = pd.DataFrame(trajectories)
        trace.to_csv(out/"trajectories.csv", index=False)
        pd.DataFrame(changes).to_csv(out/"support_events.csv", index=False)
        trace.groupby(["scenario_id", "method", "step"])[
            ["recall", "euclidean_error", "selected_sq_error", "omission_loss"]
        ].agg(["mean", "std", "count"]).to_csv(out/"trajectory_summary.csv")

    summary, contrasts = [], []
    dimensions = ["experiment_id", "scenario_id", "mode", "n", "p", "s", "rho",
                  "tau", "epsilon", "delta", "noise", "dgp", "distribution",
                  "allocation", "initial_hits"]
    for _, cell in frame.groupby("scenario_id", sort=True):
        ids = cell.iloc[0][dimensions].to_dict()
        for name, sub in cell.groupby("method", sort=True):
            ok = sub[sub.status == "ok"]
            counts = dict(n_attempted=len(sub), n_ok=len(ok), n_failed=len(sub)-len(ok))
            if ok.empty:
                summary.append(dict(ids, method=name, metric="status", **counts))
                continue
            for metric in METRICS:
                if metric not in ok:
                    continue
                values = ok[metric].dropna().to_numpy()
                if not len(values):
                    continue
                stats = statistics(values)
                if metric in ("coverage", "initial_coverage", "stress_signal_selected"):
                    hits = int(np.sum(values))
                    interval = binomtest(hits, len(values)).proportion_ci(method="wilson")
                    stats.update(successes=hits, lower=interval.low, upper=interval.high)
                summary.append(dict(ids, method=name, metric=metric, **counts, **stats))
        for first, second in paired_pairs(set(cell.method)):
            ok = cell[cell.status == "ok"]
            left = ok[ok.method == first].set_index("rep_id")
            right = ok[ok.method == second].set_index("rep_id")
            joined = left.join(right, how="inner", lsuffix="_a", rsuffix="_b", validate="one_to_one")
            for stream in ("train_seed", "test_seed"):
                if not (joined[stream+"_a"] == joined[stream+"_b"]).all():
                    raise ValueError("Cannot pair methods with different data seeds")
            for metric in METRICS:
                if metric in left and metric in right:
                    values = (joined[metric+"_a"]-joined[metric+"_b"]).dropna().to_numpy()
                    if len(values):
                        contrasts.append(dict(ids, first=first, second=second,
                                              metric=metric, **statistics(values)))
    table = pd.DataFrame(summary)
    table.to_csv(out/"summary.csv", index=False)
    pd.DataFrame(contrasts, columns=dimensions+["first", "second", "metric", "count",
                                               "mean", "sd", "mcse", "lower", "upper"]
                 ).to_csv(out/"paired.csv", index=False)
    if figures and "mean" in table:
        plot(table, out)


def plot(table, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics = ["l2_error", "excess_ql", "coverage", "recall"]
    view = table[table.metric.isin(metrics)].copy()
    if view.empty:
        return
    experiment = view.experiment_id.iloc[0]
    mode = view["mode"].iloc[0]
    if experiment == "main":
        view = view[(view.n == view.n.max()) & (view.rho == view.rho.max())]
        metrics = metrics[:3]
    view.to_csv(out/"plot_source.csv", index=False)
    budgets = sorted(view.epsilon.unique())
    fig, axes = plt.subplots(len(budgets), len(metrics), squeeze=False,
                             figsize=(4*len(metrics), 3*len(budgets)+1),
                             layout="constrained")
    colors = dict(zip(sorted(view.method.unique()), plt.cm.tab10.colors, strict=False))
    handles = {}
    for epsilon, row in zip(budgets, axes):
        for metric, ax in zip(metrics, row):
            subset = view[(view.metric == metric) & (view.epsilon == epsilon)]
            labels = sorted(subset.scenario_id.unique())
            for method, data in subset.groupby("method", sort=True):
                data = data.sort_values("scenario_id")
                x = list(data.tau) if experiment == "main" else [labels.index(c) for c in data.scenario_id]
                line, = ax.plot(x, data["mean"], "o-", label=method, color=colors.get(method))
                handles[method] = line
            if experiment == "main":
                ax.set_xlabel("Quantile")
                ax.set_xticks(sorted(subset.tau.unique()))
            elif labels:
                ax.set_xlabel("Scenario index (see plot_source.csv)")
                ax.set_xticks(list(range(len(labels))), [str(i) for i in range(len(labels))])
            ax.set_title(f"{metric.replace('_', ' ')} · ε={epsilon:g}")
    if handles:
        fig.legend(handles.values(), handles.keys(), loc="outside lower center", ncol=min(5, len(handles)))
    fig.suptitle(f"{experiment} · {mode}")
    fig.savefig(out/"overview.png", dpi=140)
    plt.close(fig)
