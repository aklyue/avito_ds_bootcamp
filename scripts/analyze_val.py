import pickle
import sys
from collections import Counter

import numpy as np

from price_extraction.config import MODEL_PATH, NONE_LABEL, DATA_DIR
from price_extraction.data import extract_chat_candidates, read_chats
from price_extraction.features import build_features


def to_matrix(rows, feat_names):
    arr = np.zeros((len(rows), len(feat_names)), dtype=np.float32)
    for i, f in enumerate(rows):
        for j, name in enumerate(feat_names):
            arr[i, j] = f.get(name, 0.0)
    return arr


def main():
    with open(MODEL_PATH, 'rb') as f:
        bundle = pickle.load(f)
    clf = bundle['clf']
    feat_names = bundle['feat_names']
    threshold = bundle['threshold']
    chats = read_chats(DATA_DIR / 'val.csv')
    rows = []
    groups = []
    for chat in chats:
        cands = extract_chat_candidates(chat)
        feats = build_features(chat, cands)
        start = len(rows)
        rows.extend(feats)
        groups.append((chat, start, len(rows), cands))
    probs = clf.predict_proba(to_matrix(rows, feat_names))[:, 1] if rows else np.array([])
    stats = Counter()
    samples = {}
    for chat, start, end, cands in groups:
        tgt = chat.target
        cand_texts = {c.text for c in cands}
        pred = NONE_LABEL
        best_prob = 0.0
        if end > start:
            best = max(range(start, end), key=lambda i: probs[i])
            best_prob = probs[best]
            if probs[best] >= threshold:
                pred = rows[best]['_text']
        if tgt == pred and tgt == NONE_LABEL:
            cat = 'correct_none'
        elif tgt == pred:
            cat = 'correct_price'
        elif tgt == NONE_LABEL:
            cat = 'false_positive'
        elif pred == NONE_LABEL:
            cat = 'miss_none' if tgt in cand_texts else 'miss_not_candidate'
        else:
            cat = 'wrong_selection'
        stats[(chat.vertical, cat)] += 1
        samples.setdefault((chat.vertical, cat), []).append((chat, pred, best_prob, cands))
    out = open('outputs/val_analysis.txt', 'w', encoding='utf-8')
    cats = ['correct_price', 'correct_none', 'miss_not_candidate', 'miss_none', 'wrong_selection', 'false_positive']
    for v in ['Goods', 'Transport', 'Realty', 'Services']:
        out.write(f'=== {v} ===\n')
        for c in cats:
            out.write(f'  {c}: {stats[(v, c)]}\n')
    for v in ['Services']:
        for c in ['miss_not_candidate', 'wrong_selection', 'false_positive']:
            out.write(f'\n##### {v} {c} #####\n')
            for chat, pred, best_prob, cands in samples.get((v, c), [])[:25]:
                out.write('=' * 50 + '\n')
                out.write(f"{chat.chat_id} TARGET={chat.target!r} PRED={pred!r} prob={best_prob:.2f}\n")
                for m in chat.payload:
                    out.write(('B: ' if not m['side'] else 'S: ') + m['text'].replace('\n', ' ')[:350] + '\n')
                out.write('CANDS: ' + ' | '.join(repr(x.text) for x in cands) + '\n')
    out.close()
    print('done')


if __name__ == '__main__':
    main()
