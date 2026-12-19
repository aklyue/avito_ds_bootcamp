import argparse
import logging
import os
import pickle

import numpy as np
import torch

from price_extraction.config import (
    BASE_TRANSFORMER_DIR,
    BASE_TRANSFORMER_MAX_LENGTH,
    BASE_TRANSFORMER_PATH,
    DATA_DIR,
    MODEL_PATH,
    NONE_LABEL,
    TRANSFORMER_PATH,
    VERTICALS,
)
from price_extraction.data import read_chats
from price_extraction.inference import build_examples, to_matrix
from price_extraction.transformer import (
    collect_contexts,
    load_local_bert,
    load_transformer,
    predict_probabilities,
)

log = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description='Tune per-vertical ensemble weights and thresholds')
    parser.add_argument('--val', default=str(DATA_DIR / 'val.csv'))
    parser.add_argument('--model', default=str(MODEL_PATH))
    parser.add_argument('--transformer', default=str(TRANSFORMER_PATH))
    parser.add_argument('--base-transformer', default=str(BASE_TRANSFORMER_PATH))
    return parser.parse_args()


def evaluate_config(chats_best, targets, threshold):
    p_total = 0
    c_total = 0
    t_total = 0
    for (p, text), target in zip(chats_best, targets):
        if target != NONE_LABEL:
            t_total += 1
        pred = text if p >= threshold else NONE_LABEL
        if pred != NONE_LABEL:
            p_total += 1
            if pred == target:
                c_total += 1
    return 2 * c_total / (p_total + t_total) if (p_total + t_total) else 0.0


def main():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    args = parse_args()
    with open(args.model, 'rb') as f:
        bundle = pickle.load(f)
    chats = read_chats(args.val)
    rows, groups = build_examples(chats)
    contexts, _, _ = collect_contexts(chats)

    feat_probs = bundle['clf'].predict_proba(to_matrix(rows, bundle['feat_names']))[:, 1]
    tokenizer, tiny_model = load_transformer(bundle['transformer_name'])
    tiny_model.load_state_dict(torch.load(args.transformer, map_location='cpu'))
    tiny_probs = predict_probabilities(tiny_model, tokenizer, contexts)

    base_probs = None
    if BASE_TRANSFORMER_DIR.exists() and args.base_transformer and os.path.exists(args.base_transformer):
        base_tokenizer, base_model = load_local_bert(BASE_TRANSFORMER_DIR)
        base_model.load_state_dict(torch.load(args.base_transformer, map_location='cpu'))
        base_probs = predict_probabilities(
            base_model, base_tokenizer, contexts, max_length=BASE_TRANSFORMER_MAX_LENGTH)

    vertical_weights = {}
    thresholds = {}
    macro_scores = []
    for vertical in VERTICALS:
        indices = []
        for chat, s, e in groups:
            if chat.vertical == vertical:
                indices.append((s, e, chat.target))
        best = (-1.0, None, None)
        for wb in ([0.0] if base_probs is None else np.arange(0.0, 1.01, 0.1)):
            for wt in np.arange(0.0, 1.001 - wb, 0.1):
                wb = float(wb)
                wt = float(wt)
                wf = max(0.0, round(1.0 - wb - wt, 1))
                probs = wt * tiny_probs + wf * feat_probs
                if base_probs is not None:
                    probs = probs + wb * base_probs
                best_per_chat = []
                targets = []
                for s, e, target in indices:
                    if e > s:
                        bi = max(range(s, e), key=lambda i: probs[i])
                        best_per_chat.append((float(probs[bi]), rows[bi]['_text']))
                    else:
                        best_per_chat.append((0.0, NONE_LABEL))
                    targets.append(target)
                for threshold in np.arange(0.10, 0.86, 0.05):
                    score = evaluate_config(best_per_chat, targets, float(threshold))
                    if score > best[0]:
                        best = (score, (round(float(wb), 1), round(float(wt), 1), wf), round(float(threshold), 2))
        macro_scores.append(best[0])
        wb, wt, wf = best[1]
        vertical_weights[vertical] = {
            'base': wb if base_probs is not None else 0.0,
            'tiny': wt,
            'feat': wf,
        }
        thresholds[vertical] = best[2]
        log.info('%s f1=%.4f weights=%s threshold=%.2f', vertical, best[0], vertical_weights[vertical], best[2])

    macro = sum(macro_scores) / len(VERTICALS)
    log.info('val macro_f1=%.4f', macro)
    bundle.update({
        'use_transformer': True,
        'base_transformer_dir': str(BASE_TRANSFORMER_DIR),
        'base_max_length': BASE_TRANSFORMER_MAX_LENGTH,
        'vertical_weights': vertical_weights,
        'thresholds': thresholds,
        'blend_weight': 0.0,
    })
    with open(args.model, 'wb') as f:
        pickle.dump(bundle, f)
    log.info('saved bundle to %s', args.model)


if __name__ == '__main__':
    main()
