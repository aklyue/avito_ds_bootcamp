import argparse
import logging
import pickle

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .config import DATA_DIR, MODEL_PATH, NONE_LABEL, OUTPUTS_DIR, VERTICALS
from .data import extract_chat_candidates, read_chats
from .features import build_features
from .metrics import compute_counts, f1_scores

log = logging.getLogger(__name__)


def build_examples(chats):
    rows = []
    groups = []
    for chat in chats:
        candidates = extract_chat_candidates(chat)
        feats = build_features(chat, candidates)
        start = len(rows)
        rows.extend(feats)
        groups.append((chat, start, len(rows)))
    return rows, groups


def to_matrix(rows, feat_names):
    arr = np.zeros((len(rows), len(feat_names)), dtype=np.float32)
    for i, f in enumerate(rows):
        for j, name in enumerate(feat_names):
            arr[i, j] = f.get(name, 0.0)
    return arr


def labeled_matrix(rows, groups, feat_names):
    X = to_matrix(rows, feat_names)
    y = np.zeros(len(rows), dtype=np.int32)
    for chat, start, end in groups:
        if chat.target and chat.target != NONE_LABEL:
            for i in range(start, end):
                if rows[i]['_text'] == chat.target:
                    y[i] = 1
    return X, y


def select_predictions(rows, groups, probabilities, threshold):
    predictions = []
    for chat, start, end in groups:
        target = NONE_LABEL
        if end > start:
            best = max(range(start, end), key=lambda i: probabilities[i])
            if probabilities[best] >= threshold:
                target = rows[best]['_text']
        predictions.append((chat.chat_id, chat.vertical, target))
    return predictions


def evaluate_at(rows, groups, probabilities, threshold):
    preds = select_predictions(rows, groups, probabilities, threshold)
    truths = [(chat.target, chat.vertical) for chat, _, _ in groups]
    pred_pairs = [(target, vertical) for _, vertical, target in preds]
    counts = compute_counts(truths, pred_pairs)
    f1 = f1_scores(counts)
    return sum(f1.values()) / len(VERTICALS), f1, preds


def parse_args():
    parser = argparse.ArgumentParser(description='Train buyer price extraction model')
    parser.add_argument('--train', default=str(DATA_DIR / 'train.csv'))
    parser.add_argument('--val', default=str(DATA_DIR / 'val.csv'))
    parser.add_argument('--model', default=str(MODEL_PATH))
    parser.add_argument('--thresholds', default='0.05,0.1,0.15,0.2,0.25,0.3,0.35,0.4,0.45,0.5')
    parser.add_argument('--seed', type=int, default=42)
    return parser.parse_args()


def main():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    args = parse_args()
    train_chats = read_chats(args.train)
    val_chats = read_chats(args.val)
    log.info('loaded %d train chats, %d val chats', len(train_chats), len(val_chats))

    tr_rows, tr_groups = build_examples(train_chats)
    va_rows, va_groups = build_examples(val_chats)
    log.info('candidates: train=%d val=%d', len(tr_rows), len(va_rows))

    feat_names = [k for k in tr_rows[0].keys() if not k.startswith('_')]
    Xtr, ytr = labeled_matrix(tr_rows, tr_groups, feat_names)
    log.info('positive candidates: %d', int(ytr.sum()))

    clf = HistGradientBoostingClassifier(
        max_iter=400,
        learning_rate=0.06,
        max_depth=6,
        min_samples_leaf=30,
        l2_regularization=1.0,
        random_state=args.seed,
        early_stopping=True,
        validation_fraction=0.1,
    )
    clf.fit(Xtr, ytr)
    log.info('model trained')

    Xva = to_matrix(va_rows, feat_names)
    probs = clf.predict_proba(Xva)[:, 1]

    best = None
    for th in [float(x) for x in args.thresholds.split(',')]:
        macro, f1, _ = evaluate_at(va_rows, va_groups, probs, th)
        log.info('threshold=%.2f macro_f1=%.4f %s', th, macro,
                 ' '.join(f'{v}={f1[v]:.3f}' for v in VERTICALS))
        if best is None or macro > best[0]:
            best = (macro, th, f1)

    macro, threshold, f1 = best
    log.info('best threshold=%.2f macro_f1=%.4f', threshold, macro)

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(args.model, 'wb') as f:
        pickle.dump({
            'clf': clf,
            'feat_names': feat_names,
            'threshold': threshold,
        }, f)
    log.info('saved model to %s', args.model)


if __name__ == '__main__':
    main()
