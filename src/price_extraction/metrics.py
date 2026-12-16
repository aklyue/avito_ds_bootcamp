from __future__ import annotations

from collections import Counter

from .config import NONE_LABEL, VERTICALS


def compute_counts(truths, predictions):
    P = Counter()
    T = Counter()
    C = Counter()
    for (tt, tv), (pt, pv) in zip(truths, predictions):
        t_non = tt != NONE_LABEL and tt is not None
        p_non = pt != NONE_LABEL and pt is not None
        if t_non:
            T[tv] += 1
        if p_non:
            P[pv] += 1
        if t_non and p_non and tt == pt:
            C[tv] += 1
    return P, T, C


def f1_scores(counts):
    P, T, C = counts
    out = {}
    for v in VERTICALS:
        denom = P[v] + T[v]
        out[v] = 2 * C[v] / denom if denom else 0.0
    return out


def evaluate(truths, predictions):
    counts = compute_counts(truths, predictions)
    f1 = f1_scores(counts)
    return {
        'f1': f1,
        'macro_f1': sum(f1.values()) / len(VERTICALS),
        'counts': counts,
    }
