import argparse
import logging
import pickle

import lightgbm as lgb
import numpy as np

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


def select_predictions(rows, groups, probabilities, thresholds):
    predictions = []
    for chat, start, end in groups:
        target = NONE_LABEL
        if end > start:
            best = max(range(start, end), key=lambda i: probabilities[i])
            threshold = thresholds.get(chat.vertical, thresholds.get('default', 0.5))
            if probabilities[best] >= threshold:
                target = rows[best]['_text']
        predictions.append((chat.chat_id, chat.vertical, target))
    return predictions


def evaluate_predictions(groups, predictions):
    truths = [(chat.target, chat.vertical) for chat, _, _ in groups]
    pred_pairs = [(target, vertical) for _, vertical, target in predictions]
    f1 = f1_scores(compute_counts(truths, pred_pairs))
    return sum(f1.values()) / len(VERTICALS), f1


def tune_thresholds(rows, groups, probabilities, grid):
    thresholds = {}
    for vertical in VERTICALS:
        best = (-1.0, grid[0])
        for th in grid:
            cand_thresholds = {'default': th}
            preds = select_predictions(rows, groups, probabilities, cand_thresholds)
            truths = [(chat.target, chat.vertical) for chat, _, _ in groups if chat.vertical == vertical]
            pred_pairs = [(target, v) for _, v, target in preds if v == vertical]
            f1 = f1_scores(compute_counts(truths, pred_pairs))[vertical]
            if f1 > best[0]:
                best = (f1, th)
        thresholds[vertical] = best[1]
    return thresholds


def parse_args():
    parser = argparse.ArgumentParser(description='Train buyer price extraction model')
    parser.add_argument('--train', default=str(DATA_DIR / 'train.csv'))
    parser.add_argument('--val', default=str(DATA_DIR / 'val.csv'))
    parser.add_argument('--model', default=str(MODEL_PATH))
    parser.add_argument('--threshold-grid', default='0.1,0.15,0.2,0.25,0.3,0.35,0.4,0.45,0.5,0.55,0.6,0.65,0.7')
    parser.add_argument('--n-estimators', type=int, default=600)
    parser.add_argument('--learning-rate', type=float, default=0.05)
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

    neg = len(ytr) - int(ytr.sum())
    pos_weight = neg / max(1, int(ytr.sum()))
    clf = lgb.LGBMClassifier(
        n_estimators=args.n_estimators,
        learning_rate=args.learning_rate,
        num_leaves=31,
        min_child_samples=25,
        subsample=0.9,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        scale_pos_weight=pos_weight,
        random_state=args.seed,
        n_jobs=-1,
        verbose=-1,
    )
    clf.fit(Xtr, ytr)
    log.info('model trained')

    Xva = to_matrix(va_rows, feat_names)
    probs = clf.predict_proba(Xva)[:, 1]

    grid = [float(x) for x in args.threshold_grid.split(',')]
    thresholds = tune_thresholds(va_rows, va_groups, probs, grid)
    preds = select_predictions(va_rows, va_groups, probs, thresholds)
    macro, f1 = evaluate_predictions(va_groups, preds)
    log.info('thresholds %s', {k: round(v, 2) for k, v in thresholds.items()})
    log.info('val macro_f1=%.4f %s', macro, ' '.join(f'{v}={f1[v]:.3f}' for v in VERTICALS))

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(args.model, 'wb') as f:
        pickle.dump({
            'clf': clf,
            'feat_names': feat_names,
            'thresholds': thresholds,
        }, f)
    log.info('saved model to %s', args.model)


if __name__ == '__main__':
    main()
