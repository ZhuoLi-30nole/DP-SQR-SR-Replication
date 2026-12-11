"""Support-trajectory diagnostics for the shared-start SR/IHT comparison.

The functions here are deliberately independent of the simulation driver.
They compute support membership, deletion/recovery sets, error decompositions,
and the peeling inclusion-probability bound from information already produced
by the original algorithm. No function draws random numbers.
"""
from __future__ import annotations

import math
from typing import Iterable

import numpy as np


def active_coordinates(truth: np.ndarray, forced: Iterable[int] = ()) -> np.ndarray:
    """Nonzero true coordinates that are not forced into every support."""
    truth = np.asarray(truth, dtype=float)
    forced_mask = np.zeros(truth.size, dtype=bool)
    forced_idx = np.asarray(list(forced), dtype=int)
    if forced_idx.size:
        forced_mask[forced_idx] = True
    return np.flatnonzero((truth != 0) & ~forced_mask)


def state_record(*, algorithm: str, step: int, support: np.ndarray, coef: np.ndarray,
                 truth: np.ndarray, active: np.ndarray) -> dict:
    """Metrics for one released state on a common active-variable basis."""
    support = np.asarray(support, dtype=int)
    coef = np.asarray(coef, dtype=float)
    truth = np.asarray(truth, dtype=float)
    active = np.asarray(active, dtype=int)
    selected = np.isin(active, support)
    n_selected = int(selected.sum())
    n_omitted = int(active.size - n_selected)
    recall = float(n_selected / active.size) if active.size else float("nan")
    selected_error = float(np.sum((coef - truth[support]) ** 2))
    omission_loss = float(np.sum(truth[active[~selected]] ** 2))
    total_error = selected_error + omission_loss
    return {
        "algorithm": algorithm,
        "step": int(step),
        "support": support.tolist(),
        "coef": coef.tolist(),
        "support_size": int(support.size),
        "n_active_selected": n_selected,
        "n_active_omitted": n_omitted,
        "recall": recall,
        "full_support": int(n_omitted == 0),
        "selected_sq_error": selected_error,
        "omission_loss": omission_loss,
        "total_sq_error": total_error,
        "euclidean_error": math.sqrt(max(total_error, 0.0)),
    }


def update_record(*, step: int, support_before: np.ndarray, support_after: np.ndarray,
                  truth: np.ndarray, active: np.ndarray,
                  omission_before: float, omission_after: float) -> dict:
    """Deletion/recovery sets and their weighted costs for one IHT update."""
    support_before = np.asarray(support_before, dtype=int)
    support_after = np.asarray(support_after, dtype=int)
    truth = np.asarray(truth, dtype=float)
    active = np.asarray(active, dtype=int)
    in_before = np.isin(active, support_before)
    in_after = np.isin(active, support_after)
    deleted = active[in_before & ~in_after]
    recovered = active[~in_before & in_after]
    deletion_cost = float(np.sum(truth[deleted] ** 2))
    recovery_benefit = float(np.sum(truth[recovered] ** 2))
    delta = float(omission_after - omission_before)
    return {
        "step": int(step),
        "n_active_before": int(in_before.sum()),
        "n_active_omitted_before": int((~in_before).sum()),
        "deleted_indices": deleted.tolist(),
        "deleted_weights": truth[deleted].tolist(),
        "n_deleted": int(deleted.size),
        "recovered_indices": recovered.tolist(),
        "recovered_weights": truth[recovered].tolist(),
        "n_recovered": int(recovered.size),
        "n_active_after": int(in_after.sum()),
        "full_support_before": int(bool(in_before.all())) if active.size else 1,
        "full_support_after": int(bool(in_after.all())) if active.size else 1,
        "recall_before": float(in_before.mean()) if active.size else float("nan"),
        "recall_after": float(in_after.mean()) if active.size else float("nan"),
        "deletion_cost": deletion_cost,
        "recovery_benefit": recovery_benefit,
        "omission_loss_before": float(omission_before),
        "omission_loss_after": float(omission_after),
        "omission_loss_delta": delta,
        "identity_residual": float(delta - (deletion_cost - recovery_benefit)),
        "net_cost": float(deletion_cost - recovery_benefit),
    }


def psi_upper(z: np.ndarray | float, *, P: int, k: int) -> np.ndarray:
    """Psi_{P,k}(z) evaluated on the log scale and clipped at one."""
    z = np.asarray(z, dtype=float)
    if not (1 <= k < P):
        raise ValueError("Require 1 <= k < P")
    log_psi = math.log(k) - math.log(P - k + 1) + z
    return np.exp(np.minimum(0.0, log_psi))


def candidate_records(*, step: int, support: np.ndarray, coef: np.ndarray,
                      proposal: np.ndarray, scale: float, eta: float,
                      truth: np.ndarray, active: np.ndarray,
                      P: int, k: int) -> list[dict]:
    """Per-active-coordinate pre-selection diagnostics for one IHT update."""
    support = np.asarray(support, dtype=int)
    coef = np.asarray(coef, dtype=float)
    proposal = np.asarray(proposal, dtype=float)
    truth = np.asarray(truth, dtype=float)
    active = np.asarray(active, dtype=int)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Noise scale must be positive and finite")
    if not np.isfinite(eta) or eta <= 0:
        raise ValueError("Step size must be positive and finite")
    in_support = np.isin(active, support)
    support_position = {int(j): p for p, j in enumerate(support)}
    rows = []
    for j, selected in zip(active, in_support):
        position = support_position.get(int(j))
        current = float(coef[position]) if position is not None else 0.0
        score = float(proposal[j])
        rows.append({
            "step": int(step),
            "j": int(j),
            "beta_true": float(truth[j]),
            "beta_current": current,
            "in_support": int(selected),
            "gradient_clipped": float((current - score) / eta),
            "proposal": score,
            "abs_proposal": abs(score),
            "scale": float(scale),
            "z": abs(score) / float(scale),
            "pi_upper": float(psi_upper(abs(score) / float(scale), P=P, k=k)),
            "P": int(P),
            "k": int(k),
        })
    return rows
