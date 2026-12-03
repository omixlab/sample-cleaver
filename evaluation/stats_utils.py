"""
cleaver.evaluation.stats_utils
==============================
Automated statistical testing pipeline with normality verification and
Compact Letter Display (CLD / Tukey-Dunn letters) generation:
  1. Shapiro-Wilk normality test per group.
  2. If all groups pass normality (p > 0.05) and variance homogeneity (Levene p > 0.05):
       -> One-Way ANOVA + Tukey HSD post-hoc test.
     Otherwise:
       -> Kruskal-Wallis H test + Dunn's post-hoc test (Holm-Bonferroni adjusted).
  3. Maximal-clique Compact Letter Display (a, b, c...) ordered so 'a' denotes
     the best group (lowest error when lower_is_better=True, highest score otherwise).
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multicomp import pairwise_tukeyhsd
import scikit_posthocs as sp
import networkx as nx


def compute_cld_from_p_matrix(
    groups_ordered: List[str],
    p_matrix: pd.DataFrame,
    alpha: float = 0.05,
) -> Dict[str, str]:
    """Build deterministic Compact Letter Display ordered by `groups_ordered` (best first -> 'a')."""
    G = nx.Graph()
    G.add_nodes_from(groups_ordered)
    for i, g1 in enumerate(groups_ordered):
        for j in range(i + 1, len(groups_ordered)):
            g2 = groups_ordered[j]
            pv = float(p_matrix.loc[g1, g2])
            if np.isnan(pv) or pv >= alpha:
                G.add_edge(g1, g2)

    rank_map = {g: idx for idx, g in enumerate(groups_ordered)}
    cliques = list(nx.find_cliques(G))
    cliques.sort(key=lambda c: (min(rank_map[x] for x in c), -len(c)))

    letters: Dict[str, List[str]] = {g: [] for g in groups_ordered}
    alphabet = "abcdefghijklmnopqrstuvwxyz"
    for idx, clique in enumerate(cliques):
        ch = alphabet[idx] if idx < len(alphabet) else f"z{idx}"
        for g in clique:
            letters[g].append(ch)
    return {g: "".join(sorted(letters[g])) for g in groups_ordered}


def compare_groups_with_cld(
    group_values: Dict[str, np.ndarray],
    lower_is_better: bool = True,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """
    Compare >= 2 groups with automatic Shapiro-Wilk normality check:
      - Normal + homoscedastic -> One-Way ANOVA + Tukey HSD
      - Otherwise              -> Kruskal-Wallis + Dunn's test (Holm-Bonferroni)
    Returns test metadata, pairwise p-value matrix, and CLD letters ordered best -> 'a'.
    """
    names = list(group_values.keys())
    arrays = [np.asarray(group_values[k], dtype=float) for k in names]
    arrays = [a[np.isfinite(a)] for a in arrays]

    # Order groups so best-performing gets letter 'a'
    medians = {k: float(np.median(a)) for k, a in zip(names, arrays)}
    means = {k: float(np.mean(a)) for k, a in zip(names, arrays)}
    ordered = sorted(names, key=lambda k: medians[k] if lower_is_better else -medians[k])

    # 1. Normality check (Shapiro-Wilk per group, sample up to 5000)
    shapiro_p = {}
    all_normal = True
    for k, a in zip(names, arrays):
        if len(a) >= 3 and np.std(a) > 1e-12:
            _, pv = stats.shapiro(a[:5000])
            shapiro_p[k] = float(pv)
            if pv <= alpha:
                all_normal = False
        else:
            shapiro_p[k] = 0.0
            all_normal = False

    # 2. Homogeneity of variance (Levene)
    try:
        _, lev_p = stats.levene(*arrays)
        homoscedastic = bool(lev_p > alpha)
    except Exception:
        lev_p = 0.0
        homoscedastic = False

    # 3. Choose parametric vs non-parametric omnibus + post-hoc
    long_vals = np.concatenate(arrays)
    long_grps = np.concatenate([[k] * len(a) for k, a in zip(names, arrays)])
    df_long = pd.DataFrame({"group": long_grps, "value": long_vals})

    p_mat = pd.DataFrame(1.0, index=ordered, columns=ordered, dtype=float)

    if all_normal and homoscedastic:
        method = "One-Way ANOVA + Tukey HSD"
        f_stat, omn_p = stats.f_oneway(*arrays)
        omn_stat = float(f_stat)
        omn_p = float(omn_p)
        tuk = pairwise_tukeyhsd(endog=df_long["value"], groups=df_long["group"], alpha=alpha)
        tbl = pd.DataFrame(data=tuk._results_table.data[1:], columns=tuk._results_table.data[0])
        for _, row in tbl.iterrows():
            g1, g2, pv = str(row["group1"]), str(row["group2"]), float(row["p-adj"])
            p_mat.loc[g1, g2] = pv
            p_mat.loc[g2, g1] = pv
    else:
        method = "Kruskal–Wallis + Dunn (Holm-adjusted)"
        kw_h, omn_p = stats.kruskal(*arrays)
        omn_stat = float(kw_h)
        omn_p = float(omn_p)
        if len(ordered) == 2:
            _, p_mwu = stats.mannwhitneyu(group_values[ordered[0]], group_values[ordered[1]], alternative="two-sided")
            p_mat.loc[ordered[0], ordered[1]] = float(p_mwu)
            p_mat.loc[ordered[1], ordered[0]] = float(p_mwu)
        else:
            dunn = sp.posthoc_dunn(df_long, val_col="value", group_col="group", p_adjust="holm")
            for g1 in ordered:
                for g2 in ordered:
                    p_mat.loc[g1, g2] = float(dunn.loc[g1, g2])

    cld = compute_cld_from_p_matrix(ordered, p_mat, alpha=alpha)

    return {
        "method": method,
        "all_normal": bool(all_normal),
        "levene_p": float(lev_p),
        "shapiro_p": shapiro_p,
        "omnibus_stat": round(omn_stat, 4),
        "omnibus_p": float(omn_p),
        "ordered_groups": ordered,
        "means": means,
        "medians": medians,
        "cld": cld,
        "p_matrix": p_mat,
    }
