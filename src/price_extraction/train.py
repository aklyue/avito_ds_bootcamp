import argparse
import logging
import pickle
from collections import defaultdict

import lightgbm as lgb
import numpy as np
import torch

from .config import DATA_DIR, MODEL_PATH, NONE_LABEL, OUTPUTS_DIR, TRANSFORMER_NAME, TRANSFORMER_PATH, VERTICALS
from .data import extract_chat_candidates, read_chats
from .features import build_features
from .metrics import compute_counts, f1_scores
from .transformer import collect_contexts, load_transformer, predict_probabilities, train_transformer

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


def score_chats(rows, groups, probabilities, thresholds):
    f1 = {}
    for vertical in VERTICALS:
        P = 0
        T = 0
        C = 0
        threshold = thresholds.get(vertical, thresholds.get('default', 0.5))
        for chat, start, end in groups:
            if chat.vertical != vertical:
                continue
            pred = NONE_LABEL
            if end > start:
                best = max(range(start, end), key=lambda i: probabilities[i])
                if probabilities[best] >= threshold:
                    pred = rows[best]['_text']
            if chat.target and chat.target != NONE_LABEL:
                T += 1
            if pred != NONE_LABEL:
                P += 1
                if pred == chat.target:
                    C += 1
        f1[vertical] = 2 * C / (P + T) if (P + T) else 0.0
    return sum(f1.values()) / len(VERTICALS), f1


def tune_thresholds(rows, groups, probabilities, grid):
    thresholds = {}
    for vertical in VERTICALS:
        best = (-1.0, grid[0])
        for th in grid:
            macro_th = {vertical: th}
            score = score_chats(rows, groups, probabilities, macro_th)[1][vertical]
            if score > best[0]:
                best = (score, th)
        thresholds[vertical] = best[1]
    return thresholds


def tune_blend(rows, groups, feat_probs, tr_probs, grid, thresholds_grid):
    best = None
    for w in grid:
        probs = w * tr_probs + (1 - w) * feat_probs
        thresholds = tune_thresholds(rows, groups, probs, thresholds_grid)
        macro, f1 = score_chats(rows, groups, probs, thresholds)
        log.info('blend=%.1f macro_f1=%.4f %s', w, macro, ' '.join(f'{v}={f1[v]:.3f}' for v in VERTICALS))
        if best is None or macro > best[0]:
            best = (macro, w, thresholds, f1)
    return best


def parse_args():
    parser = argparse.ArgumentParser(description='Train buyer price extraction model')
    parser.add_argument('--train', default=str(DATA_DIR / 'train.csv'))
    parser.add_argument('--val', default=str(DATA_DIR / 'val.csv'))
    parser.add_argument('--model', default=str(MODEL_PATH))
    parser.add_argument('--transformer', default=str(TRANSFORMER_PATH))
    parser.add_argument('--no-transformer', action='store_true')
    parser.add_argument('--transformer-epochs', type=int, default=3)
    parser.add_argument('--transformer-lr', type=float, default=4e-5)
    parser.add_argument('--transformer-batch-size', type=int, default=64)
    parser.add_argument('--threshold-grid', default='0.1,0.15,0.2,0.25,0.3,0.35,0.4,0.45,0.5,0.55,0.6,0.65,0.7,0.75,0.8')
    parser.add_argument('--blend-grid', default='0.0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0')
    parser.add_argument('--n-estimators', type=int, default=600)
    parser.add_argument('--learning-rate', type=float, default=0.05)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    args.transformer_name = TRANSFORMER_NAME
    return args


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

    pos = int(ytr.sum())
    neg = len(ytr) - pos
    clf = lgb.LGBMClassifier(
        n_estimators=args.n_estimators,
        learning_rate=args.learning_rate,
        num_leaves=31,
        min_child_samples=25,
        subsample=0.9,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        scale_pos_weight=neg / max(1, pos),
        random_state=args.seed,
        n_jobs=-1,
        verbose=-1,
    )
    clf.fit(Xtr, ytr)
    Xva = to_matrix(va_rows, feat_names)
    feat_probs = clf.predict_proba(Xva)[:, 1]
    log.info('feature model trained')

    thresholds_grid = [float(x) for x in args.threshold_grid.split(',')]
    bundle = {
        'clf': clf,
        'feat_names': feat_names,
        'use_transformer': False,
        'blend_weight': 0.0,
        'thresholds': {},
        'transformer_name': args.transformer_name,
    }

    if not args.no_transformer:
        tr_ctx, tr_labels, _ = collect_contexts(train_chats)
        va_ctx, _, _ = collect_contexts(val_chats)
        log.info('contexts: train=%d val=%d', len(tr_ctx), len(va_ctx))
        tokenizer, model = load_transformer(args.transformer_name)
        tr_group_map = [(chat, start, end) for chat, start, end in va_groups]

        def eval_fn(net):
            probs = predict_probabilities(net, tokenizer, va_ctx)
            thresholds = tune_thresholds(va_rows, tr_group_map, probs, thresholds_grid)
            macro, _ = score_chats(va_rows, tr_group_map, probs, thresholds)
            return macro

        model, best_epoch_score = train_transformer(
            model, tokenizer, tr_ctx, tr_labels,
            epochs=args.transformer_epochs,
            lr=args.transformer_lr,
            batch_size=args.transformer_batch_size,
            seed=args.seed,
            eval_fn=eval_fn,
            log_fn=log.info,
        )
        log.info('transformer trained, best eval macro_f1=%.4f', best_epoch_score)
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), args.transformer)
        log.info('saved transformer to %s', args.transformer)

        tr_probs = predict_probabilities(model, tokenizer, va_ctx)
        blend_grid = [float(x) for x in args.blend_grid.split(',')]
        best = tune_blend(va_rows, va_groups, feat_probs, tr_probs, blend_grid, thresholds_grid)
        macro, weight, thresholds, f1 = best
        log.info('chosen blend=%.1f macro_f1=%.4f %s', weight, macro, ' '.join(f'{v}={f1[v]:.3f}' for v in VERTICALS))
        bundle.update({
            'use_transformer': True,
            'blend_weight': weight,
            'thresholds': thresholds,
            'transformer_name': args.transformer_name,
        })
    else:
        thresholds = tune_thresholds(va_rows, va_groups, feat_probs, thresholds_grid)
        macro, f1 = score_chats(va_rows, va_groups, feat_probs, thresholds)
        log.info('thresholds %s', {k: round(v, 2) for k, v in thresholds.items()})
        log.info('val macro_f1=%.4f %s', macro, ' '.join(f'{v}={f1[v]:.3f}' for v in VERTICALS))
        bundle['thresholds'] = thresholds

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(args.model, 'wb') as f:
        pickle.dump(bundle, f)
    log.info('saved model bundle to %s', args.model)


if __name__ == '__main__':
    main()
