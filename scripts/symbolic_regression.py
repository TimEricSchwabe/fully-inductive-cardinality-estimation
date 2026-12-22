"""D1 -- end-to-end symbolic expressions for the FICE decoder (RQ1, decoder half of RQ2).

Kickoff WS 26/27, Sec. 5.1 / 5.3 / 5.4 / 7 (D1). Input: the ``extraction.pt``
files from ``scripts/data_extraction.py`` (decoder inputs + outputs captured
with DecoderCapture). No FICE model is loaded.

RQ1: for a fixed query family (default: 2- and 3-stars) on a controlled graph,
can the decoder be replaced by an expression of bounded complexity without a
substantial loss in fidelity to the decoder?

The proj_m columns are the only ones that see the DIRECTION of the embeddings at
order 1: u_m are the principal axes of the relation embeddings h_i of the family,
fitted on the fit split only (the target is not used). All other order-1/2 columns
are rotation invariant and nearly constant after the final LayerNorm, so without
proj_m direction only enters through tri_sum. "Order" always refers to interactions
between the embeddings inside the decoder; with conditioning, h_i itself already
depends on the whole query. ``--n-proj 0`` gives the previous column set.

Procedure (per run):
 1. Query family: queries of type ``--query-type`` (default ``star``) with
    k in ``--k`` triples (default 2 3).
 2. Invariant feature columns of increasing interaction order (Sec. 7, D1),
    computed from the decoder's edge features (count features + query-specific
    relation embeddings h_r):
        order 1: k, sum_log_o = sum_i log(1+o_i), norm_sum, norm_mean, norm_max, norm_min,
                 proj_m = sum_i <h_i, u_m> for m = 1..``--n-proj``
        order 2: dot_sum = sum_{i<j} <h_i,h_j>, gram_eig_max, dot_max, dot_min
        order 3: tri_sum = sum_{i<j<l} sum_a h_ia h_ja h_la
 3. Target: y_FICE = the decoder's prediction (log-cardinality). Never the true
    cardinality (Sec. 5.1).
 4. Fixed split, stratified by k: fit split for PySR, report split for all
    numbers (Sec. 5.4).
 5. PySR three times (columns up to order 1, 2, 3) x ``--search-seeds`` seeds.
    The complete Pareto front (complexity vs. fit loss and report-split MSE) is
    saved for every search.
 6. Selection rule, fixed BEFORE looking at results (Sec. 5.4):
    PySR's ``model_selection="best"`` -- among the expressions whose fit loss is
    below 1.5x the lowest fit loss, the one with the highest PySR score (largest
    drop in log-loss per unit of complexity). Only the fit split is used.
 7. On the report split (Sec. 5.1), for the selected expression:
        fidelity : MSE(expr, y_FICE) in log space, q-error between expr and FICE
        accuracy : q-error of the expression w.r.t. the true cardinality
        reference: q-error of FICE w.r.t. the true cardinality
    and the same for the baselines (Sec. 5.3): constant (mean of the fit target),
    independence sum_i log(1+o_i) (literal, and affinely calibrated a*x+b on the
    fit split), pairwise max-ent P2 (star queries), FICE.
    linear_proj<m>: least squares on (1, k, proj_1..proj_m), a PySR-free order-1
    reference that shows how many axes are needed.
    Fidelity is additionally reported on the 3-star part of the report split.

q-errors are computed on 1 + cardinality (predictions are log(1 + c)):
q(a, b) = exp(|a - b|). Expressions and baselines are clipped at 0 like FICE in
evaluation (relu) before computing accuracy.

Requirements: ``pip install pysr`` (the first run installs Julia automatically,
this takes a few minutes once). sympy, pandas, scikit-learn, matplotlib are in
the project venv.

Usage (from the repository root):
    python scripts/symbolic_regression.py                              # all runs under output/extraction_v2
    python scripts/symbolic_regression.py --files output/extraction_v2/fano_sc_all_s0/run_.../extraction.pt
    python scripts/symbolic_regression.py --niterations 40 --search-seeds 0   # quick test
    python scripts/symbolic_regression.py --features-only              # only write feature tables, no PySR

Only extractions of v2 models are accepted; the results for the older models stay in
output/symbolic_regression.

Output (default ``output/symbolic_regression_v2/``; PySR outputs do not belong in git):
    <experiment>/<run>/features.csv               feature columns, y_FICE, split
    <experiment>/<run>/pca.npz                    axes u_m, mean, explained variance ratio
    <experiment>/<run>/pareto_order<k>_seed<s>.csv complete Pareto front per search
    <experiment>/<run>/pareto.png                 report-split MSE vs. complexity, orders 1-3
    <experiment>/<run>/summary.csv                selected expression + metrics per order/seed, baselines
    summary.csv                                   all runs
"""
from __future__ import annotations
import argparse
import itertools
import json
import logging
import math
import re
import sys
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
logger = logging.getLogger("symbolic_regression")

ORDER_COLUMNS = {
    1: ["k", "sum_log_o", "norm_sum", "norm_mean", "norm_max", "norm_min"],
    2: ["dot_sum", "gram_eig_max", "dot_max", "dot_min"],
    3: ["tri_sum"],
}
RELATION_COUNT_COLUMN = 1     # relation_occurrences = [0, count, 0]; edge_counts[:, 1] = log1p(o_i)
P2_MAX_PREDICATES = 16        # exact enumeration over 2^m states


def columns_up_to(order: int, proj_columns: Sequence[str] = ()) -> List[str]:
    """Columns of interaction order <= ``order``; the projection columns are order 1."""
    return ORDER_COLUMNS[1] + list(proj_columns) + [c for o in range(2, order + 1) for c in ORDER_COLUMNS[o]]


# --------------------------------------------------------------------------- features (Sec. 7, D1)
def query_features(q: dict, count_features: str) -> Dict[str, float]:
    H = q["relation_embeddings"].double().numpy()          # [k, d]
    k = H.shape[0]
    norms = np.linalg.norm(H, axis=1)
    if count_features == "raw":                             # decoder input = log1p(o_i)
        sum_log_o = float(q["edge_counts"].double().numpy()[:, RELATION_COUNT_COLUMN].sum())
    else:
        sum_log_o = float("nan")                            # counts not recoverable from decoder input
    pairs = list(itertools.combinations(range(k), 2))
    dots = [float(H[i] @ H[j]) for i, j in pairs]
    gram = H @ H.T
    tri = [float((H[i] * H[j] * H[l]).sum()) for i, j, l in itertools.combinations(range(k), 3)]
    return {
        "k": float(k),
        "sum_log_o": sum_log_o,
        "norm_sum": float(norms.sum()), "norm_mean": float(norms.mean()),
        "norm_max": float(norms.max()), "norm_min": float(norms.min()),
        "dot_sum": float(sum(dots)),
        "gram_eig_max": float(np.linalg.eigvalsh(gram).max()),
        "dot_max": max(dots) if dots else 0.0,
        "dot_min": min(dots) if dots else 0.0,
        "tri_sum": float(sum(tri)),
    }


def fit_pca(queries: List[dict], n_components: int):
    """Principal axes of the relation embeddings of ``queries`` (one row per triple).

    Returns (axes [m, d], mean [d], explained variance ratio [m]). m can be smaller
    than ``n_components`` if the embeddings have lower rank. The sign of each axis is
    fixed (largest entry positive) so that the columns are reproducible."""
    H = np.concatenate([q["relation_embeddings"].double().numpy() for q in queries])
    mean = H.mean(axis=0)
    _, s, Vt = np.linalg.svd(H - mean, full_matrices=False)
    rank = int((s > s[0] * 1e-10).sum()) if s[0] > 0 else 0
    m = min(n_components, rank)
    axes = Vt[:m]
    signs = np.sign(axes[np.arange(m), np.abs(axes).argmax(axis=1)])
    return axes * signs[:, None], mean, (s[:m] ** 2 / max((s ** 2).sum(), 1e-300))


def projection_features(queries: List[dict], axes: np.ndarray) -> np.ndarray:
    """[n_queries, m] matrix of sum_i <h_i, u_m>."""
    return np.array([(q["relation_embeddings"].double().numpy() @ axes.T).sum(axis=0) for q in queries])


# --------------------------------------------------------------------------- metrics (Sec. 5.1)
def qerr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """q-error between two log(1+c) predictions."""
    return np.exp(np.abs(np.asarray(a, float) - np.asarray(b, float)))


def evaluate(pred: np.ndarray, y_fice: np.ndarray, y_true_log: np.ndarray, k: np.ndarray) -> Dict[str, float]:
    pred = np.asarray(pred, float)
    ok = np.isfinite(pred)
    if not ok.all():
        return {"fidelity_mse": np.inf, "fidelity_q_median": np.inf, "fidelity_q_max": np.inf,
                "fidelity_mse_3star": np.inf, "accuracy_q_median": np.inf, "accuracy_q_max": np.inf,
                "n_nonfinite": int((~ok).sum())}
    q_fid = qerr(pred, y_fice)
    q_acc = qerr(np.maximum(pred, 0.0), y_true_log)
    m3 = k == 3
    return {
        "fidelity_mse": float(np.mean((pred - y_fice) ** 2)),
        "fidelity_q_median": float(np.median(q_fid)),
        "fidelity_q_max": float(q_fid.max()),
        "fidelity_mse_3star": float(np.mean((pred[m3] - y_fice[m3]) ** 2)) if m3.any() else np.nan,
        "accuracy_q_median": float(np.median(q_acc)),
        "accuracy_q_max": float(q_acc.max()),
        "n_nonfinite": 0,
    }


# --------------------------------------------------------------------------- P2 baseline (Sec. 5.3)
def _fit_p2(X: np.ndarray, ridge: float = 1e-9):
    """Pairwise max-ent model over the 2^m occurrence states (as fit_p2 in probe_controlled.py)."""
    n, m = X.shape
    states = ((np.arange(2 ** m)[:, None] >> np.arange(m)) & 1).astype(float)
    terms = [c for kk in (1, 2) for c in itertools.combinations(range(m), kk)]
    feats = lambda rows: np.stack([rows[:, list(t)].prod(1) for t in terms], 1)
    F = feats(states); dmean = feats(X).mean(0); theta = np.zeros(len(terms))
    for _ in range(400):
        z = F @ theta; z -= z.max(); p = np.exp(z); p /= p.sum()
        g = dmean - F.T @ p - ridge * theta
        if np.abs(g).max() < 1e-11:
            break
        Fc = F - F.T @ p
        H = (Fc * p[:, None]).T @ Fc + ridge * np.eye(len(terms))
        step = np.linalg.solve(H + 1e-12 * np.eye(len(terms)), g)
        ll0 = theta @ dmean - np.logaddexp.reduce(F @ theta); a = 1.0
        for _bt in range(30):
            if (theta + a * step) @ dmean - np.logaddexp.reduce(F @ (theta + a * step)) >= ll0 - 1e-12:
                break
            a *= 0.5
        theta = theta + a * step
    z = F @ theta; z -= z.max(); p = np.exp(z); p /= p.sum()
    return states, p


class P2Baseline:
    """P2 estimate of a star's cardinality: n_subjects * P2(all predicates present)
    * prod_i (mean #objects of p_i per subject having p_i). Exact multiplicity for
    constant fan-out; an approximation otherwise."""

    def __init__(self, nt_path: Path, relation_to_id: Dict[str, int]):
        per_subject = defaultdict(lambda: defaultdict(int))
        with open(nt_path, encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 3 and parts[1] in relation_to_id:
                    per_subject[parts[0]][relation_to_id[parts[1]]] += 1
        self.rel_ids = sorted(set(relation_to_id.values()))
        if len(self.rel_ids) > P2_MAX_PREDICATES:
            raise ValueError(f"{len(self.rel_ids)} predicates: P2 enumeration too large")
        col = {r: i for i, r in enumerate(self.rel_ids)}
        subjects = list(per_subject)
        X = np.zeros((len(subjects), len(self.rel_ids)))
        C = np.zeros_like(X)
        for r, s in enumerate(subjects):
            for rid, c in per_subject[s].items():
                X[r, col[rid]] = 1
                C[r, col[rid]] = c
        self.col, self.n_subjects = col, len(subjects)
        with np.errstate(invalid="ignore", divide="ignore"):
            self.mult = np.where(X.sum(0) > 0, C.sum(0) / X.sum(0), 1.0)
        self.states, self.p = _fit_p2(X)

    def predict_log(self, relation_ids: List[int]) -> float:
        cols = [self.col[int(r)] for r in relation_ids]
        mask = np.all(self.states[:, cols] == 1, axis=1)
        card = self.p[mask].sum() * self.n_subjects * float(np.prod(self.mult[cols]))
        return math.log1p(card)


def p2_predictions(queries: List[dict], meta: dict) -> Optional[np.ndarray]:
    try:
        qs_meta = meta["query_sets"][0]
        ds = qs_meta["dataset"]
        nt = REPO_ROOT / "data" / ds.lower() / "raw" / f"{ds.lower()}.nt"
        if not nt.exists():
            logger.warning(f"  P2 skipped: {nt} not found")
            return None
        p2 = P2Baseline(nt, qs_meta["relation_to_id"])
        return np.array([p2.predict_log(q["relation_ids"].tolist()) for q in queries])
    except Exception as exc:
        logger.warning(f"  P2 skipped: {exc}")
        return None


# --------------------------------------------------------------------------- PySR
def make_pysr(seed: int, args, run_dir: Path, tag: str):
    from pysr import PySRRegressor
    kw = dict(
        niterations=args.niterations,
        binary_operators=["+", "-", "*", "/"],
        unary_operators=["exp", "log"],
        nested_constraints={"exp": {"exp": 0, "log": 0}, "log": {"exp": 0, "log": 0}},
        maxsize=args.maxsize,
        populations=args.populations,
        model_selection="best",          # fixed selection rule, see module docstring
        random_state=seed,
        deterministic=True,
        parallelism="serial",
        progress=False,
        verbosity=0,
        output_directory=str(run_dir / "pysr"),
        run_id=tag,
    )
    try:
        return PySRRegressor(**kw)
    except TypeError:                    # older PySR (< 1.0) argument names
        for key in ("parallelism", "output_directory", "run_id"):
            kw.pop(key, None)
        kw.update(procs=0, multithreading=False)
        return PySRRegressor(**kw)


def run_search(Xf, yf, Xr, cols, seed, args, run_dir, tag):
    """One PySR search. Returns (pareto DataFrame with report-split MSE, selected row index)."""
    model = make_pysr(seed, args, run_dir, tag)
    model.fit(Xf[cols].to_numpy(), yf, variable_names=cols)
    eqs = model.equations_.reset_index(drop=True).copy()
    rep_pred = []
    for i in range(len(eqs)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rep_pred.append(np.asarray(model.predict(Xr[cols].to_numpy(), index=i), float))
    best = model.get_best()
    sel = int(eqs.index[(eqs["equation"] == best["equation"]) & (eqs["complexity"] == best["complexity"])][0])
    return eqs, rep_pred, sel


# --------------------------------------------------------------------------- per run
def process(path: Path, args) -> List[dict]:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    meta, queries = blob["meta"], blob["queries"]
    experiment, run = meta.get("experiment", path.parent.parent.name), meta.get("run", path.parent.name)
    if "seed_count_labels" not in ((meta.get("config") or {}).get("relation_gnn") or {}):
        raise ValueError(f"{path} is not an extraction of a v2 model (trained before the fixes)")
    count_features = (meta.get("config") or {}).get("count_features", "raw")
    if meta.get("prediction_mode", "log-cardinality") != "log-cardinality":
        logger.warning(f"  {experiment}: prediction_mode={meta.get('prediction_mode')}")

    fam = [q for q in queries
           if (args.query_type is None or q.get("query_type") == args.query_type)
           and q["num_triples"] in args.k
           and not str(q.get("query_set_name", "")).endswith("oversample_queries")]
    logger.info(f"=== {experiment}/{run}: {len(fam)} queries "
                f"(type={args.query_type}, k={args.k}, conditioning={meta.get('conditioning')})")
    if len(fam) < 10:
        logger.warning("  fewer than 10 queries in the family, skipped")
        return []

    df = pd.DataFrame([query_features(q, count_features) for q in fam])
    df.insert(0, "query_idx", [q["query_idx"] for q in fam])
    df["relation_ids"] = [" ".join(map(str, q["relation_ids"].tolist())) for q in fam]
    df["y_fice"] = [q["fice_prediction"] for q in fam]
    df["gnn_output"] = [q["gnn_output"] for q in fam]
    df["true_log_card"] = [q["true_log_cardinality"] for q in fam]   # for accuracy only, never a target
    idx_fit, idx_rep = train_test_split(np.arange(len(df)), test_size=args.report_frac,
                                        random_state=args.split_seed, stratify=df["k"])
    df["split"] = "fit"
    df.loc[idx_rep, "split"] = "report"

    out_dir = args.output_dir / experiment / run
    out_dir.mkdir(parents=True, exist_ok=True)

    # order-1 projection columns; the axes are fitted on the fit split only
    proj_cols: List[str] = []
    if args.n_proj > 0:
        axes, pca_mean, evr = fit_pca([fam[i] for i in idx_fit], args.n_proj)
        proj_cols = [f"proj_{m + 1}" for m in range(len(axes))]
        df[proj_cols] = projection_features(fam, axes)
        np.savez(out_dir / "pca.npz", axes=axes, mean=pca_mean, explained_variance_ratio=evr)
        logger.info(f"  PCA: {len(axes)} axes, cumulative explained variance {np.round(np.cumsum(evr), 4).tolist()}")
    df.to_csv(out_dir / "features.csv", index=False)

    fit, rep = df[df.split == "fit"], df[df.split == "report"]
    yf = fit["y_fice"].to_numpy()
    yr, yr_true, kr = rep["y_fice"].to_numpy(), rep["true_log_card"].to_numpy(), rep["k"].to_numpy()
    base = {"experiment": experiment, "run": run, "conditioning": meta.get("conditioning"),
            "train_seed": meta.get("seed"), "query_type": args.query_type, "k": " ".join(map(str, args.k)),
            "n_fit": len(fit), "n_report": len(rep),
            "y_fice_std_report": float(yr.std()), "max_abs_gnn_minus_fice": float((df.gnn_output - df.y_fice).abs().max())}
    rows = []

    # ---- baselines (Sec. 5.3)
    fam_rep = [fam[i] for i in rep.index]
    baselines = {
        "constant": np.full(len(rep), yf.mean()),
        "independence": rep["sum_log_o"].to_numpy(),                    # literal, as in Sec. 5.3
        "independence_affine": np.polyval(np.polyfit(fit["sum_log_o"], yf, 1), rep["sum_log_o"])
        if fit["sum_log_o"].notna().all() and fit["sum_log_o"].nunique() > 1 else np.full(len(rep), yf.mean()),
        "FICE": yr,
    }
    for m in range(1, len(proj_cols) + 1):
        A_fit, A_rep = (np.column_stack([np.ones(len(d)), d[["k"] + proj_cols[:m]].to_numpy()]) for d in (fit, rep))
        baselines[f"linear_proj{m}"] = A_rep @ np.linalg.lstsq(A_fit, yf, rcond=None)[0]
    if args.query_type == "star":
        p2 = p2_predictions(fam_rep, meta)
        if p2 is not None:
            baselines["P2"] = p2
    for name, pred in baselines.items():
        rows.append({**base, "method": f"baseline:{name}", "order": "", "search_seed": "",
                     "complexity": "", "expression": "", **evaluate(pred, yr, yr_true, kr)})

    if args.features_only:
        pd.DataFrame(rows).to_csv(out_dir / "summary.csv", index=False)
        return rows

    # ---- PySR, orders 1..3 x search seeds (Sec. 7, D1 / Sec. 5.4)
    fronts = {}
    for order in (1, 2, 3):
        cols = [c for c in columns_up_to(order, proj_cols) if df[c].notna().all()]
        for seed in args.search_seeds:
            tag = f"order{order}_seed{seed}"
            logger.info(f"  PySR {tag} ({len(cols)} columns)")
            eqs, rep_pred, sel = run_search(fit, yf, rep, cols, seed, args, out_dir, tag)
            eqs["report_mse"] = [float(np.mean((p - yr) ** 2)) if np.all(np.isfinite(p)) else np.inf for p in rep_pred]
            eqs["selected"] = False
            eqs.loc[sel, "selected"] = True
            keep = [c for c in ("complexity", "loss", "score", "report_mse", "selected", "equation", "sympy_format")
                    if c in eqs.columns]
            eqs[keep].to_csv(out_dir / f"pareto_{tag}.csv", index=False)
            fronts[(order, seed)] = eqs
            rows.append({**base, "method": "pysr", "order": order, "search_seed": seed,
                         "complexity": int(eqs.loc[sel, "complexity"]),
                         "expression": str(eqs.loc[sel, "equation"]),
                         **evaluate(rep_pred[sel], yr, yr_true, kr)})

    plot_fronts(fronts, baselines, yr, out_dir / "pareto.png", f"{experiment}/{run}")
    pd.DataFrame(rows).to_csv(out_dir / "summary.csv", index=False)
    return rows


def plot_fronts(fronts, baselines, yr, path: Path, title: str) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    colors = {1: "tab:blue", 2: "tab:orange", 3: "tab:green"}
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    seen = set()
    for (order, _seed), eqs in fronts.items():
        e = eqs[np.isfinite(eqs["report_mse"])]
        ax.plot(e["complexity"], e["report_mse"], marker="o", ms=3, lw=1, alpha=0.8, color=colors[order],
                label=f"order ≤ {order}" if order not in seen else None)
        s = e[e["selected"]]
        ax.scatter(s["complexity"], s["report_mse"], s=60, facecolors="none", edgecolors=colors[order])
        seen.add(order)
    const_mse = float(np.mean((baselines["constant"] - yr) ** 2))
    ax.axhline(const_mse, ls="--", color="grey", lw=1, label="constant baseline")
    ax.set_yscale("symlog", linthresh=1e-6)
    ax.set_xlabel("expression complexity")
    ax.set_ylabel("report-split MSE to ŷ_FICE (log space)")
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def print_summary(rows: List[dict]) -> None:
    if not rows:
        return
    df = pd.DataFrame(rows)
    for (exp, run), g in df.groupby(["experiment", "run"], sort=False):
        print(f"\n=== {exp}/{run}  (conditioning={g.conditioning.iloc[0]}, n_fit={g.n_fit.iloc[0]}, "
              f"n_report={g.n_report.iloc[0]}, std(ŷ_FICE)={g.y_fice_std_report.iloc[0]:.3g})")
        print(f"  {'method':22s} {'cplx':>4s} {'fid MSE':>9s} {'fid MSE 3*':>10s} {'fid q med':>9s} "
              f"{'fid q max':>9s} {'acc q med':>9s}  expression")
        for _, r in g.iterrows():
            name = r.method if r.method != "pysr" else f"pysr order≤{r.order} s{r.search_seed}"
            print(f"  {name:22s} {str(r.complexity):>4s} {r.fidelity_mse:9.2e} {r.fidelity_mse_3star:10.2e} "
                  f"{r.fidelity_q_median:9.3f} {r.fidelity_q_max:9.3f} {r.accuracy_q_median:9.3f}  {r.expression}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--extraction-root", type=Path, default=REPO_ROOT / "output" / "extraction_v2")
    ap.add_argument("--files", type=Path, nargs="*", default=None, help="explicit extraction.pt file(s)")
    ap.add_argument("--output-dir", type=Path, default=REPO_ROOT / "output" / "symbolic_regression_v2")
    ap.add_argument("--query-type", default="star", help="query family type ('none' = all types)")
    ap.add_argument("--k", type=int, nargs="+", default=[2, 3], help="numbers of triples in the family")
    ap.add_argument("--report-frac", type=float, default=0.3, help="share of the report (held-out) split")
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--search-seeds", type=int, nargs="+", default=[0, 1, 2], help="PySR seeds (>= 3, Sec. 5.4)")
    ap.add_argument("--niterations", type=int, default=100)
    ap.add_argument("--populations", type=int, default=15)
    ap.add_argument("--maxsize", type=int, default=25, help="maximum expression complexity")
    ap.add_argument("--n-proj", type=int, default=5,
                    help="number of PCA projection columns proj_m of order 1 (0 = off, previous column set)")
    ap.add_argument("--features-only", action="store_true", help="write features + baselines, skip PySR")
    args = ap.parse_args()
    if str(args.query_type).lower() == "none":
        args.query_type = None
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    files = args.files or sorted(args.extraction_root.glob("**/extraction.pt"))
    if not files:
        logger.error(f"no extraction.pt under {args.extraction_root} - run scripts/data_extraction.py first")
        sys.exit(1)
    if not args.features_only:
        try:
            import pysr  # noqa: F401
        except ImportError:
            logger.error("PySR is not installed: pip install pysr  (or run with --features-only)")
            sys.exit(1)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "settings.json").write_text(json.dumps(
        {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items() if k != "files"}, indent=2))

    rows = []
    for f in files:
        try:
            rows.extend(process(Path(f), args))
        except Exception as exc:
            logger.exception(f"failed: {f}: {exc}")
    print_summary(rows)
    if rows:
        pd.DataFrame(rows).to_csv(args.output_dir / "summary.csv", index=False)
        logger.info(f"saved {args.output_dir / 'summary.csv'}")


if __name__ == "__main__":
    main()
