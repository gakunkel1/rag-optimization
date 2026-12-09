import pandas as pd
import numpy as np

def median_p95(group_series, n_boot=10000, ci=95, seed=42, batch_size=1000):
    """
    Compute median and p95 for pandas Series with percentile-based bootstrap CI.
    """
    values = group_series.dropna().to_numpy(dtype=float)
    n = len(values)
    if n == 0:
        return pd.Series({
            'median': np.nan,
            'median_ci_lower': np.nan,
            'median_ci_upper': np.nan,
            'p95': np.nan,
            'p95_ci_lower': np.nan,
            'p95_ci_upper': np.nan,
            'n_samples': 0
        })
        
    rng = np.random.default_rng(seed)
    boot = np.empty((n_boot, 2))
    for start in range(0, n_boot, batch_size):
        stop = min(start + batch_size, n_boot)
        sample = values[rng.integers(0, n, size=(stop - start, n))]
        boot[start:stop] = np.percentile(sample, [50, 95], axis=1).T
    
    alpha = (100 - ci) / 2
    (med_lo, p95_lo), (med_hi, p95_hi) = np.percentile(boot, [alpha, 100 - alpha], axis=0)
    
    return pd.Series({
        'median': np.median(values),
        'median_ci_lower': med_lo,
        'median_ci_upper': med_hi,
        'p95': np.percentile(values, 95),
        'p95_ci_lower': p95_lo,
        'p95_ci_upper': p95_hi,
        'n_samples': n
    })

def bootstrap_ci(group_series, n_boot=1000, ci=95, seed=42):
    """
    Compute mean and percentile-based bootstrap CI for pandas Series.
    """
    # Drop NaNs and convert to numpy array
    values = group_series.dropna().to_numpy()
    
    # Undefined if no samples
    if len(values) == 0:
        return pd.Series({
            'mean': np.nan,
            'ci_lower': np.nan,
            'ci_upper': np.nan,
            'n_samples': 0
        })
        
    # Set seed
    np.random.seed(seed)
    
    # Vectorized bootstrap resampling w/ replacement: shape (n_boot, len(values))
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(n_boot, len(values)))
    resampled_matrix = values[indices]
    
    # Calculate mean for each bootstrap sample
    bootstrap_means = np.mean(resampled_matrix, axis=1)
    
    # Confidence interval percentiles
    alpha = (100 - ci) / 2
    ci_lower = np.percentile(bootstrap_means, alpha)
    ci_upper = np.percentile(bootstrap_means, 100 - alpha)
    
    return pd.Series({
        'mean': np.mean(values),
        'ci_lower': ci_lower,
        'ci_upper': ci_upper,
        'n_samples': len(values)
    })
    
def cluster_bootstrap_ci(values, clusters, n_boot=10000, ci=95, seed=42, batch_size=1000):
    """Mean with percentile bootstrap CI. Resample entire clusters."""
    df = pd.DataFrame({"v": np.asarray(values, float), "c": np.asarray(clusters)}).dropna(subset=["v"])
    if df.empty:
        return pd.Series({
            "mean": np.nan,
            "ci_lower": np.nan,
            "ci_upper": np.nan,
            "n_samples": 0,
            "n_clusters": 0
        })
    g = df.groupby("c")["v"].agg(["sum", "count"])
    sums, counts = g["sum"].to_numpy(), g["count"].to_numpy()
    k = len(sums)
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    for start in range(0, n_boot, batch_size):
        stop = min(start + batch_size, n_boot)
        idx = rng.integers(0, k, size=(stop - start, k))
        means[start:stop] = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    alpha = (100 - ci) / 2
    lo, hi = np.percentile(means, [alpha, 100 - alpha])
    return pd.Series({
        "mean": df["v"].mean(),
        "ci_lower": lo,
        "ci_upper": hi,
        "n_samples": len(df),
        "n_clusters": k             
    })
    
def paired_bootstrap_diff(a: pd.Series, b: pd.Series, n_boot=10000, seed=42):
    """a, b: Series indexed by question_id for 2 conditions"""
    a, b = a.align(b, join="inner")
    d = (a - b).dropna().to_numpy()
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(axis=1)
    return d.mean(), *np.percentile(means, [2.5, 97.5])

RERANKERS = ["null_reranker", "cross_encoder_reranker", "llm_reranker"]
CHUNKERS = ["chunks_fixed_size", "chunks_recursive_char", "chunks_semantic"]

# Pairwise comparison
RERANKER_PAIRS = [("cross_encoder_reranker", "null_reranker"),
                  ("llm_reranker", "null_reranker"),
                  ("cross_encoder_reranker", "llm_reranker")]

CHUNKER_PAIRS = [("chunks_recursive_char", "chunks_fixed_size"),
                 ("chunks_semantic", "chunks_fixed_size"),
                 ("chunks_semantic", "chunks_recursive_char")]

def _cluster_weights(rng, k, size):
    """Bootstrap weights for resampling k clusters."""
    idx = rng.integers(0, k, size=(size, k))
    flat = (idx + np.arange(size)[:, None] * k).ravel()
    return np.bincount(flat, minlength=size * k).reshape(size, k).astype(float)

def _bootstrap_p(boot, null=0.0):
    """Two-sided percentile bootstrap p-value for H0"""
    b = len(boot)
    lower = (np.sum(boot <= null) + 1) / (b + 1)
    upper = (np.sum(boot >= null) + 1) / (b + 1)
    return min(1.0, 2 * min(lower, upper))

def paired_cluster_bootstrap(a, b, clusters, binary=False, n_boot=10000, ci=95, seed = 42, batch_size=1000):
    """Paired comparison of 2 conditions using same queries.
    
    a, b: per-query values for 2 conditions (arrays)
    clusters: per-query cluster ID (paper_id in QASPER, question_id in MultiHop-RAG)
    binary: True for 0/1 metrics (EM & Hit@5)
    """
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    keep = ~(np.isnan(a) | np.isnan(b))
    frame = pd.DataFrame({"c": np.asarray(clusters)[keep], "a": a[keep], "b": b[keep]})
    frame["d"] = frame["a"] - frame["b"]
    frame["one"] = 1.0
    frame["a2"], frame["b2"], frame["d2"] = frame["a"] ** 2, frame["b"] ** 2, frame["d"] ** 2
    frame["a_only"] = ((frame["a"] == 1) & (frame["b"] == 0)).astype(float)
    frame["b_only"] = ((frame["a"] == 0) & (frame["b"] == 1)).astype(float)
    cols = ["one", "d", "a", "a2", "b", "b2", "d2", "a_only", "b_only"]
    
    # Totals by cluster
    S = frame.groupby("c")[cols].sum().to_numpy()
    k = len(S)
    
    def stats(T):
        """T: totals, shape (r, len(cols)) -> dict of stats w/ shapes (r,)"""
        n, sd_, sa, sa2, sb, sb2, sd2, ao, bo = T.T
        with np.errstate(divide="ignore", invalid="ignore"):
            diff = sd_ / n
            sd_a = np.sqrt(np.maximum(sa2 - sa ** 2 / n, 0) / (n - 1))
            sd_b = np.sqrt(np.maximum(sb2 - sb ** 2 / n, 0) / (n - 1))
            sd_d = np.sqrt(np.maximum(sd2 - sd_ ** 2 / n, 0) / (n - 1))
            out = {"diff": diff}
            if binary:
                out["discordant"] = (ao + bo) / n
                out["odds_ratio"] = np.where(bo > 0, ao / bo, (ao + 0.5) / (bo + 0.5))
            else:
                out["d_z"] = diff / sd_d
                out["d_av"] = diff / ((sd_a + sd_b) / 2)
        return out
    
    est = {key: float(v[0]) for key, v in stats(S.sum(axis=0, keepdims=True)).items()}
    
    rng = np.random.default_rng(seed)
    boot = {key: np.empty(n_boot) for key in est}
    for start in range(0, n_boot, batch_size):
        stop = min(start + batch_size, n_boot)
        T = _cluster_weights(rng, k, stop - start) @ S
        for key, v in stats(T).items():
            boot[key][start:stop] = v
    
    alpha = (100 - ci) / 2
    out = {"n": int(S[:, 0].sum()), "n_clusters": k, "diff": est["diff"]}
    out["ci_lower"], out["ci_upper"] = np.percentile(boot["diff"], [alpha, 100 - alpha])
    out["p"] = _bootstrap_p(boot["diff"])
    for key in est:
        if key == "diff":
            continue
        out[key] = est[key]
        if key == "discordant":
            continue
        lo, hi = np.percentile(boot[key][np.isfinite(boot[key])], [alpha, 100 - alpha])
        out[f"{key}_ci_lower"], out[f"{key}_ci_upper"] = lo, hi
    return pd.Series(out)


def holm(pvalues):
    """Holm-Bonferroni adjusted p-values keeping order from input."""
    p = np.asarray(pvalues, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def pairwise_family(df, metric, binary, n_boot=10000, seed=42,
                    reranker_pairs=RERANKER_PAIRS, chunker_pairs=CHUNKER_PAIRS,
                    chunkers=CHUNKERS, rerankers=RERANKERS):
    """Paired comparisons for one dataset and one metric
        - each reranker pair w/in each chunking method (3x3)
        - each chunking pair w/in each reranker (3x3)
        
    Apply Holm correction across the 18 tests.
    
    df has one 1 row per query x condition for a single dataset
    cols = query_id, cluster_id, chunking_method, reranker_tier, metric
    """
    wide = df.pivot(index=["query_id", "cluster_id"],
                    columns=["chunking_method", "reranker_tier"], values=metric)
    clusters = wide.index.get_level_values("cluster_id").to_numpy()
    
    jobs = []
    for c in chunkers:
        for first, second in reranker_pairs:
            jobs.append(("reranker", c, (c, first), (c, second), first, second))
    for r in rerankers:
        for first, second in chunker_pairs:
            jobs.append(("chunking", r, (first, r), (second, r), first, second))
            
    rows = []
    for family, held, col_a, col_b, first, second in jobs:
        res = paired_cluster_bootstrap(wide[col_a], wide[col_b], clusters,
                                       binary=binary, n_boot=n_boot, seed=seed)
        rows.append(pd.concat([pd.Series({"family": family, "held_constant": held,
                                          "first": first, "second": second}), res]))
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out["p"])
    return out


def _tau_b_rows(X, Y):
    """Kendall's tau-b between cols of X & Y, row by row. Shape (r, m) each."""
    i, j = np.triu_indices(X.shape[1], k=1)
    sx = np.sign(X[:, i] - X[:, j])
    sy = np.sign(Y[:, i] - Y[:, j])
    with np.errstate(divide="ignore", invalid="ignore"):
        return (sx * sy).sum(axis=1) / np.sqrt((sx ** 2).sum(axis=1) * (sy ** 2).sum(axis=1))
    

def kendall_tau_bootstrap(df, x_metric, y_metric="generation_token_level_f1",
                         n_boot=10000, ci=95, seed=42, batch_size=1000):
    """Kendall's tau-b between how conditions rank on 2 metrics for 1 dataset
        (e.g, Hit@5 after reranking vs. token F1 across all 9 chunking x reranking conditions)
        with cluster bootstrap percentile CI.
        
        For each resample: redraw clusters, recompute means for each condition for the 2 metrics
        from same sample of queries, recompute tau.
        
        Return (summary Series, DataFrame of condition means)
    """
    d = df.assign(condition=df["chunking_method"] + " | " + df["reranker_tier"])
    g = d.groupby(["cluster_id", "condition"])
    Sx, Cx = (g[x_metric].sum().unstack(fill_value=0), g[x_metric].count().unstack(fill_value=0))
    Sy, Cy = (g[y_metric].sum().unstack(fill_value=0), g[y_metric].count().unstack(fill_value=0))
    conds = Sx.columns
    Sy, Cy = Sy[conds], Cy[conds]
    Sx, Cx, Sy, Cy = (m.to_numpy(float) for m in (Sx, Cx, Sy, Cy))
    k = Sx.shape[0]
    
    mx, my = Sx.sum(0) / Cx.sum(0), Sy.sum(0) / Cy.sum(0)
    tau = float(_tau_b_rows(mx[None, :], my[None, :])[0])
    
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot)
    for start in range(0, n_boot, batch_size):
        stop = min(start + batch_size, n_boot)
        W = _cluster_weights(rng, k, stop - start)
        boot[start:stop] = _tau_b_rows((W @ Sx) / (W @ Cx), (W @ Sy) / (W @ Cy))
        
    alpha = (100 - ci) / 2
    lo, hi = np.nanpercentile(boot, [alpha, 100 - alpha])
    summary = pd.Series({"x_metric": x_metric, "y_metric": y_metric,
                         "n_conditions": len(conds), "tau_b": tau,
                         "ci_lower": lo, "ci_upper": hi})
    means = pd.DataFrame({"condition": conds, x_metric: mx, y_metric: my})
    means["rank_x"] = means[x_metric].rank(ascending=False)
    means["rank_y"] = means[y_metric].rank(ascending=False)
    return summary, means.sort_values("rank_x").reset_index(drop=True)
        