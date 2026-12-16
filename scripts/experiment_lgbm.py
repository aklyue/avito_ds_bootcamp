import logging
import numpy as np
import lightgbm as lgb
from price_extraction.config import DATA_DIR, VERTICALS, NONE_LABEL
from price_extraction.data import extract_chat_candidates, read_chats
from price_extraction.features import build_features
from price_extraction.metrics import compute_counts, f1_scores


def build_examples(chats):
    rows = []
    groups = []
    for chat in chats:
        cands = extract_chat_candidates(chat)
        feats = build_features(chat, cands)
        start = len(rows)
        rows.extend(feats)
        groups.append((chat, start, len(rows)))
    return rows, groups


def to_matrix(rows, names):
    arr = np.zeros((len(rows), len(names)), dtype=np.float32)
    for i, f in enumerate(rows):
        for j, n in enumerate(names):
            arr[i, j] = f.get(n, 0.0)
    return arr


def main():
    logging.basicConfig(level=logging.INFO)
    tr = read_chats(DATA_DIR / 'train.csv')
    va = read_chats(DATA_DIR / 'val.csv')
    tr_rows, tr_groups = build_examples(tr)
    va_rows, va_groups = build_examples(va)
    names = [k for k in tr_rows[0] if not k.startswith('_')]
    Xtr = to_matrix(tr_rows, names)
    Xva = to_matrix(va_rows, names)
    ytr = np.zeros(len(tr_rows), dtype=np.int32)
    for chat, s, e in tr_groups:
        if chat.target and chat.target != NONE_LABEL:
            for i in range(s, e):
                if tr_rows[i]['_text'] == chat.target:
                    ytr[i] = 1
    wpos = (len(ytr) - ytr.sum()) / max(1, ytr.sum())
    clf = lgb.LGBMClassifier(
        n_estimators=600, learning_rate=0.05, num_leaves=31,
        min_child_samples=25, subsample=0.9, subsample_freq=1,
        colsample_bytree=0.8, reg_lambda=1.0, scale_pos_weight=wpos,
        random_state=42, n_jobs=-1, verbose=-1)
    clf.fit(Xtr, ytr)
    probs = clf.predict_proba(Xva)[:, 1]
    best_per_v = {}
    for v in VERTICALS:
        best = (-1, 0.0)
        for th in np.arange(0.05, 0.85, 0.05):
            truths = []
            preds = []
            for chat, s, e in va_groups:
                if chat.vertical != v:
                    continue
                pred = NONE_LABEL
                if e > s:
                    bi = max(range(s, e), key=lambda i: probs[i])
                    if probs[bi] >= th:
                        pred = va_rows[bi]['_text']
                truths.append((chat.target, v))
                preds.append((pred, v))
            f1 = f1_scores(compute_counts(truths, preds))[v]
            if f1 > best[0]:
                best = (f1, round(float(th), 2))
        best_per_v[v] = best
    print('per vertical', best_per_v)
    print('macro', sum(b[0] for b in best_per_v.values()) / 4)


if __name__ == '__main__':
    main()
