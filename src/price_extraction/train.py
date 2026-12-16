from __future__ import annotations

import argparse
import logging
import pickle

import lightgbm as lgb
import numpy as np
import torch

from .config import (
    BLEND_GRID,
    DATA_DIR,
    DEFAULT_THRESHOLD,
    LEARNING_RATE,
    MODEL_PATH,
    N_ESTIMATORS,
    NONE_LABEL,
    OUTPUT_DIR,
    SEED,
    THRESHOLD_GRID,
    TRANSFORMER_BATCH_SIZE,
    TRANSFORMER_EPOCHS,
    TRANSFORMER_LEARNING_RATE,
    TRANSFORMER_NAME,
    TRANSFORMER_PATH,
    VERTICALS,
)
from .data import read_chats
from .inference import build_examples, to_matrix
from .transformer import collect_contexts, load_transformer, predict_probabilities, train_transformer

log = logging.getLogger(__name__)


def labeled_matrix(rows: list[dict], groups: list[tuple], feat_names: list[str]):
    X = to_matrix(rows, feat_names)
    y = np.zeros(len(rows), dtype=np.int32)
    for chat, start, end in groups:
        if chat.target and chat.target != NONE_LABEL:
            for i in range(start, end):
                if rows[i]['_text'] == chat.target:
                    y[i] = 1
    return X, y


def score_chats(rows: list[dict], groups: list[tuple], probabilities, thresholds: dict) -> tuple[float, dict]:
    f1 = {}
    for vertical in VERTICALS:
        p_total = 0
        t_total = 0
        c_total = 0
        threshold = thresholds.get(vertical, thresholds.get('default', DEFAULT_THRESHOLD))
        for chat, start, end in groups:
            if chat.vertical != vertical:
                continue
            pred = NONE_LABEL
            if end > start:
                best = max(range(start, end), key=lambda i: probabilities[i])
                if probabilities[best] >= threshold:
                    pred = rows[best]['_text']
            if chat.target and chat.target != NONE_LABEL:
                t_total += 1
            if pred != NONE_LABEL:
                p_total += 1
                if pred == chat.target:
                    c_total += 1
        f1[vertical] = 2 * c_total / (p_total + t_total) if (p_total + t_total) else 0.0
    return sum(f1.values()) / len(VERTICALS), f1


def tune_thresholds(rows: list[dict], groups: list[tuple], probabilities, grid: list[float]) -> dict:
    thresholds = {}
    for vertical in VERTICALS:
        best = (-1.0, grid[0])
        for th in grid:
            score = score_chats(rows, groups, probabilities, {vertical: th})[1][vertical]
            if score > best[0]:
                best = (score, th)
        thresholds[vertical] = best[1]
    return thresholds


def tune_blend(rows: list[dict], groups: list[tuple], feat_probs, tr_probs, grid: list[float], thresholds_grid: list[float]) -> tuple:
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
    parser.add_argument('--transformer-epochs', type=int, default=TRANSFORMER_EPOCHS)
    parser.add_argument('--transformer-lr', type=float, default=TRANSFORMER_LEARNING_RATE)
    parser.add_argument('--transformer-batch-size', type=int, default=TRANSFORMER_BATCH_SIZE)
    parser.add_argument('--threshold-grid', default=THRESHOLD_GRID)
    parser.add_argument('--blend-grid', default=BLEND_GRID)
    parser.add_argument('--n-estimators', type=int, default=N_ESTIMATORS)
    parser.add_argument('--learning-rate', type=float, default=LEARNING_RATE)
    parser.add_argument('--seed', type=int, default=SEED)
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
    feat_probs = clf.predict_proba(to_matrix(va_rows, feat_names))[:, 1]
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

        def eval_fn(net):
            probs = predict_probabilities(net, tokenizer, va_ctx)
            thresholds = tune_thresholds(va_rows, va_groups, probs, thresholds_grid)
            macro, _ = score_chats(va_rows, va_groups, probs, thresholds)
            return macro

        model, best_epoch_score = train_transformer(
            model,
            tokenizer,
            tr_ctx,
            tr_labels,
            epochs=args.transformer_epochs,
            lr=args.transformer_lr,
            batch_size=args.transformer_batch_size,
            seed=args.seed,
            eval_fn=eval_fn,
            log_fn=log.info,
        )
        log.info('transformer trained, best eval macro_f1=%.4f', best_epoch_score)
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), args.transformer)
        log.info('saved transformer to %s', args.transformer)

        tr_probs = predict_probabilities(model, tokenizer, va_ctx)
        blend_grid = [float(x) for x in args.blend_grid.split(',')]
        macro, weight, thresholds, f1 = tune_blend(va_rows, va_groups, feat_probs, tr_probs, blend_grid, thresholds_grid)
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

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(args.model, 'wb') as f:
        pickle.dump(bundle, f)
    log.info('saved model bundle to %s', args.model)


if __name__ == '__main__':
    main()
