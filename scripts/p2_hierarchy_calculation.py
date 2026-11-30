"""Data-side maximum-entropy hierarchy and P_k star baselines (kickoff Sec. 5.3, 5.5, 9).

Everything here depends only on the data (the .nt file) and the query set. No model,
checkpoint, seed or Conditioning setting is involved, so it is computed once per dataset.

For every dataset under data/ the script

 1. builds the binary occurrence matrix X (n_subjects x m): X[s, i] = 1 iff subject s
    has at least one triple with predicate p_i. Only entities that occur as a subject are
    rows (the same convention as P2Baseline in symbolic_regression.py);
 2. fits the maximum-entropy models P_1, ..., P_K (K = min(--max-order, m)) over the 2^m
    presence states by exact enumeration. P_k matches all empirical moments
    E[x_{i1} ... x_{ij}] of order j <= k. P_1 is the independence model, P_2 the pairwise
    (Ising-type) model;
 3. reports the hierarchy: the plug-in entropy of the data, S(P_k), D_KL(data || P_k), the
    connected information of order k, I_k = D_KL(data||P_{k-1}) - D_KL(data||P_k), and a
    likelihood-ratio test for "order-k terms are needed": G_k = 2 n I_k ~ chi^2(C(m, k))
    under the null that P_{k-1} is the true model. df/(2n) is the expected value of I_k
    under that null (finite-sample noise floor). The implied interaction order is the
    largest k with p-value < --alpha (1 if none);
 4. predicts every star query (?x p_a ?y_1 . ?x p_b ?y_2 ...) with each P_k:
        card_k = n_subjects * P_k(all query predicates present) * prod_i mult_i,
    where mult_i is the mean number of objects of p_i per subject that has p_i. This is
    exact for constant fan-out and an approximation otherwise. card_1 equals the classic
    independence estimate prod_i o_i / n^(k-1) when fan-out is constant. The P_2 column is
    the P2 baseline of Sec. 5.3. Also reported: "data", the same formula with the empirical
    distribution in place of P_k, which isolates the error of the multiplicity
    approximation (q_data != 1 means the fan-out is not constant).

q-errors are computed on 1 + cardinality: q(a, b) = max((1+a)/(1+b), (1+b)/(1+a)).

Skipped: non-star queries (chains, cycles), queries with bound entities, queries that use
the same predicate twice (not representable with binary presence states). They are counted
in star_summary.csv / the log.

Usage (from the repository root):
    python scripts/p2_hierarchy_calculation.py
    python scripts/p2_hierarchy_calculation.py --datasets fano ising --max-order 4

Output (default output/p2_max_hierarchy/, not in git):
    hierarchy.csv          one row per dataset: entropies, D_KL(data||P_k), I_k, LR tests, implied order
    star_predictions.csv   one row per star query: true cardinality, P_k / data predictions, q-errors
    star_summary.csv       per dataset and star size k: median / max q-error of each model
    settings.json          arguments, git commit, SHA-256 of every input file
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import logging
import math
import re
import subprocess
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
logger = logging.getLogger("p2_hierarchy")

MAX_PREDICATES = 16              # exact enumeration over 2^m states
TRIPLE_RE = re.compile(r'^\s*(<[^>]*>|_:\S+)\s+(<[^>]*>)\s+(<[^>]*>|_:\S+|".*")\s*\.\s*$')


# --------------------------------------------------------------------------- input
def discover_datasets(data_dir: Path) -> List[Tuple[str, Path, Optional[Path]]]:
    """(name, nt_file, query_file or None) for every dataset directory under data/."""
    found = []
    for d in sorted(p for p in data_dir.iterdir() if p.is_dir() and not p.name.endswith("_queries")):
        raw = d / "raw"
        nt = next((f for f in (raw / f"{d.name}.nt", raw / "raw_dataset.nt") if f.exists()), None)
        if nt is None:
            continue
        qfile = None
        for qname in (f"{d.name}_queries", f"{d.name.removesuffix('_dataset')}_queries"):
            jsons = sorted((data_dir / qname / "raw").glob("*.json"))
            if jsons:
                qfile = jsons[0]
                break
        found.append((d.name, nt, qfile))
    return found


def load_triples(nt: Path) -> List[Tuple[str, str, str]]:
    triples = []
    with open(nt, encoding="utf-8") as f:
        for line in f:
            m = TRIPLE_RE.match(line)
            if m:
                triples.append(m.groups())
    return triples


def natural_key(s: str):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


def occurrence(triples):
    """Predicates (sorted), binary matrix X, count matrix C (n_subjects x m)."""
    preds = sorted({p for _s, p, _o in triples}, key=natural_key)
    col = {p: i for i, p in enumerate(preds)}
    counts: Dict[str, Dict[int, int]] = defaultdict(lambda: defaultdict(int))
    for s, p, _o in triples:
        counts[s][col[p]] += 1
    C = np.zeros((len(counts), len(preds)))
    for r, (_s, cs) in enumerate(counts.items()):
        for c, v in cs.items():
            C[r, c] = v
    return preds, (C > 0).astype(float), C


# --------------------------------------------------------------------------- max-ent
def all_states(m: int) -> np.ndarray:
    return ((np.arange(2 ** m)[:, None] >> np.arange(m)) & 1).astype(float)


def terms_up_to(m: int, k: int):
    return [c for j in range(1, k + 1) for c in itertools.combinations(range(m), j)]


def design(states: np.ndarray, terms) -> np.ndarray:
    return np.stack([states[:, list(t)].prod(1) for t in terms], 1)


def fit_maxent(F: np.ndarray, target: np.ndarray, ridge: float, max_iter: int, tol: float):
    """Max-ent distribution p ~ exp(F theta) with F^T p = target, by damped Newton on the
    concave dual. Returns p and the largest remaining moment gap."""
    theta = np.zeros(F.shape[1])

    def objective(th):
        z = F @ th
        return th @ target - np.logaddexp.reduce(z) - 0.5 * ridge * th @ th

    for _ in range(max_iter):
        z = F @ theta
        p = np.exp(z - np.logaddexp.reduce(z))
        g = target - F.T @ p - ridge * theta
        if np.abs(g).max() < tol:
            break
        Fc = F - F.T @ p
        H = (Fc * p[:, None]).T @ Fc + (ridge + 1e-12) * np.eye(len(theta))
        step = np.linalg.solve(H, g)
        f0, a = objective(theta), 1.0
        for _bt in range(40):
            if objective(theta + a * step) >= f0 - 1e-14:
                break
            a *= 0.5
        theta = theta + a * step
    z = F @ theta
    p = np.exp(z - np.logaddexp.reduce(z))
    return p, float(np.abs(target - F.T @ p).max())


def entropy(p: np.ndarray) -> float:
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def kl(q: np.ndarray, p: np.ndarray) -> float:
    mask = q > 0
    return float((q[mask] * (np.log(q[mask]) - np.log(np.maximum(p[mask], 1e-300)))).sum())


def chi2_sf(x: float, df: int) -> float:
    """Survival function of chi^2(df) = regularized upper incomplete gamma Q(df/2, x/2)."""
    if x <= 0:
        return 1.0
    a, z = df / 2.0, x / 2.0
    lg = math.lgamma(a)
    if z < a + 1:                     # series for P, then Q = 1 - P
        term = s = 1.0 / a
        ap = a
        for _ in range(10000):
            ap += 1
            term *= z / ap
            s += term
            if abs(term) < abs(s) * 1e-15:
                break
        return max(0.0, 1.0 - s * math.exp(-z + a * math.log(z) - lg))
    b, c, d = z + 1 - a, 1e300, 1.0 / (z + 1 - a)  # continued fraction for Q (Lentz)
    h = d
    for i in range(1, 10000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = 1e-300 if abs(d) < 1e-300 else d
        c = b + an / c
        c = 1e-300 if abs(c) < 1e-300 else c
        d = 1.0 / d
        h *= d * c
        if abs(d * c - 1) < 1e-15:
            break
    return min(1.0, math.exp(-z + a * math.log(z) - lg) * h)


# --------------------------------------------------------------------------- queries
def parse_star(q: dict, col: Dict[str, int]) -> Tuple[Optional[List[int]], str]:
    tr = q["triples"]
    if len({t[0] for t in tr}) != 1 or not tr[0][0].startswith("?"):
        return None, "not a star"
    objs = [t[2] for t in tr]
    if not all(o.startswith("?") for o in objs) or len(set(objs)) != len(objs) or tr[0][0] in objs:
        return None, "bound entity or shared object"
    preds = [t[1] for t in tr]
    if any(p.startswith("?") for p in preds):
        return None, "variable predicate"
    if len(set(preds)) != len(preds):
        return None, "repeated predicate"
    return [col.get(p, -1) for p in preds], ""


def qerr(a: float, b: float) -> float:
    return max((1 + a) / (1 + b), (1 + b) / (1 + a))


# --------------------------------------------------------------------------- main loop
def analyse(name: str, nt: Path, qfile: Optional[Path], args):
    triples = load_triples(nt)
    preds, X, C = occurrence(triples)
    n, m = X.shape
    logger.info(f"{name}: {len(triples)} triples, {n} subjects, {m} predicates")
    row = {"dataset": name, "n_triples": len(triples), "n_subjects": n, "m": m}
    if m > MAX_PREDICATES:
        logger.warning(f"  {m} predicates > {MAX_PREDICATES}: skipped")
        return {**row, "note": "too many predicates"}, [], []

    states = all_states(m)
    idx = (X * (1 << np.arange(m))).sum(1).astype(int)
    q = np.bincount(idx, minlength=2 ** m) / n
    row.update({"n_occupied_states": int((q > 0).sum()), "S_data": entropy(q)})

    K = min(args.max_order, m)
    models: Dict[int, np.ndarray] = {}
    kl_prev = None
    implied = 1
    for k in range(1, K + 1):
        F = design(states, terms_up_to(m, k))
        p, gap = fit_maxent(F, F.T @ q, args.ridge, args.max_iter, args.tol)
        models[k] = p
        d = kl(q, p)
        row.update({f"S_P{k}": entropy(p), f"KL_data_P{k}": d, f"moment_gap_P{k}": gap})
        if k >= 2:
            I = max(kl_prev - d, 0.0)
            df = math.comb(m, k)
            pval = chi2_sf(2 * n * I, df)
            row.update({f"I_{k}": I, f"df_{k}": df, f"noise_floor_I_{k}": df / (2 * n),
                        f"LR_stat_{k}": 2 * n * I, f"p_value_{k}": pval})
            if pval < args.alpha:
                implied = k
        kl_prev = d
    row["implied_order"] = implied
    row["residual_KL_beyond_max_order"] = kl_prev
    if K < m and kl_prev > row.get(f"noise_floor_I_{K}", 0) * 10:
        row["note"] = f"structure beyond order {K} possible (raise --max-order)"

    # ---- star predictions
    with np.errstate(invalid="ignore", divide="ignore"):
        mult = np.where(X.sum(0) > 0, C.sum(0) / X.sum(0), 1.0)
    pred_rows, skipped = [], defaultdict(int)
    if qfile is not None:
        col = {p: i for i, p in enumerate(preds)}
        for qi, qq in enumerate(json.load(open(qfile, encoding="utf-8"))):
            cols, reason = parse_star(qq, col)
            if cols is None:
                skipped[reason] += 1
                continue
            r = {"dataset": name, "query_index": qi, "k": len(cols),
                 "predicates": " ".join(preds[c] if c >= 0 else "<unknown>" for c in cols),
                 "true": float(qq["y"]), "split": qq.get("split", "")}
            if min(cols) < 0:
                ests = {f"P{k}": 0.0 for k in models} | {"data": 0.0}
            else:
                mask = np.all(states[:, cols] == 1, axis=1)
                factor = n * float(np.prod(mult[cols]))
                ests = {f"P{k}": float(p[mask].sum()) * factor for k, p in models.items()}
                ests["data"] = float(q[mask].sum()) * factor
            for key, est in ests.items():
                r[f"pred_{key}"] = est
                r[f"q_{key}"] = qerr(est, r["true"])
            pred_rows.append(r)
    for reason, c in skipped.items():
        logger.info(f"  skipped {c} queries: {reason}")
    row["n_star_queries"] = len(pred_rows)
    row["n_skipped_queries"] = int(sum(skipped.values()))
    row["skipped_reasons"] = "; ".join(f"{r}: {c}" for r, c in skipped.items())
    return row, pred_rows, list(models)


def summarise(pred: pd.DataFrame) -> pd.DataFrame:
    if pred.empty:
        return pd.DataFrame()
    qcols = [c for c in pred.columns if c.startswith("q_")]
    out = []
    for (ds, k), g in pred.groupby(["dataset", "k"]):
        r = {"dataset": ds, "k": k, "n_queries": len(g)}
        for c in qcols:
            v = g[c].dropna()
            r[f"{c}_median"] = float(v.median())
            r[f"{c}_max"] = float(v.max())
        out.append(r)
    return pd.DataFrame(out)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        return "unknown"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data")
    ap.add_argument("--output-dir", type=Path, default=REPO_ROOT / "output" / "p2_max_hierarchy")
    ap.add_argument("--datasets", nargs="*", help="dataset directory names (default: all)")
    ap.add_argument("--max-order", type=int, default=3)
    ap.add_argument("--alpha", type=float, default=0.01, help="significance level for the implied order")
    ap.add_argument("--ridge", type=float, default=1e-9)
    ap.add_argument("--max-iter", type=int, default=500)
    ap.add_argument("--tol", type=float, default=1e-10)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    datasets = discover_datasets(args.data_dir)
    if args.datasets:
        datasets = [d for d in datasets if d[0] in set(args.datasets)]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows, preds = [], []
    for name, nt, qfile in datasets:
        row, pr, _orders = analyse(name, nt, qfile, args)
        rows.append(row)
        preds.extend(pr)

    hier = pd.DataFrame(rows)
    pred = pd.DataFrame(preds)
    summ = summarise(pred)
    hier.to_csv(args.output_dir / "hierarchy.csv", index=False)
    pred.to_csv(args.output_dir / "star_predictions.csv", index=False)
    summ.to_csv(args.output_dir / "star_summary.csv", index=False)

    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    settings.update({
        "created": datetime.now().isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "inputs": {name: {"nt": str(nt.relative_to(REPO_ROOT)), "nt_sha256": sha256(nt),
                          "queries": str(qfile.relative_to(REPO_ROOT)) if qfile else None,
                          "queries_sha256": sha256(qfile) if qfile else None}
                   for name, nt, qfile in datasets},
    })
    with open(args.output_dir / "settings.json", "w") as f:
        json.dump(settings, f, indent=2)

    with pd.option_context("display.width", 200, "display.max_columns", 30):
        show = ["dataset", "m", "n_subjects", "KL_data_P1", "KL_data_P2", "KL_data_P3",
                "I_2", "I_3", "p_value_2", "p_value_3", "implied_order"]
        print("\n" + hier[[c for c in show if c in hier]].to_string(index=False, float_format=lambda x: f"{x:.4g}"))
        if not summ.empty:
            print("\n" + summ.to_string(index=False, float_format=lambda x: f"{x:.3g}"))
    logger.info(f"\nwritten to {args.output_dir}")


if __name__ == "__main__":
    main()
