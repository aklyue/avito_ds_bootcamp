import argparse
import csv
import logging
import pickle

import numpy as np
import torch

from .config import ANSWER_PATH, DATA_DIR, MODEL_PATH, NONE_LABEL, TRANSFORMER_PATH
from .data import extract_chat_candidates, read_chats
from .features import build_features
from .transformer import collect_contexts, load_transformer, predict_probabilities

log = logging.getLogger(__name__)


def to_matrix(rows, feat_names):
    arr = np.zeros((len(rows), len(feat_names)), dtype=np.float32)
    for i, f in enumerate(rows):
        for j, name in enumerate(feat_names):
            arr[i, j] = f.get(name, 0.0)
    return arr


def parse_args():
    parser = argparse.ArgumentParser(description='Predict buyer prices for test chats')
    parser.add_argument('--data', default=str(DATA_DIR / 'test.csv'))
    parser.add_argument('--model', default=str(MODEL_PATH))
    parser.add_argument('--transformer', default=str(TRANSFORMER_PATH))
    parser.add_argument('--output', default=str(ANSWER_PATH))
    parser.add_argument('--threshold', type=float, default=None)
    return parser.parse_args()


def main():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    args = parse_args()
    with open(args.model, 'rb') as f:
        bundle = pickle.load(f)
    clf = bundle['clf']
    feat_names = bundle['feat_names']
    thresholds = bundle.get('thresholds', {'default': bundle.get('threshold', 0.5)})
    if args.threshold is not None:
        thresholds = {'default': args.threshold}
    blend_weight = bundle.get('blend_weight', 0.0)

    chats = read_chats(args.data)
    log.info('loaded %d chats', len(chats))
    rows = []
    groups = []
    for chat in chats:
        candidates = extract_chat_candidates(chat)
        feats = build_features(chat, candidates)
        start = len(rows)
        rows.extend(feats)
        groups.append((chat.chat_id, chat.vertical, start, len(rows)))

    feat_probs = clf.predict_proba(to_matrix(rows, feat_names))[:, 1] if rows else np.array([])
    probs = feat_probs
    if bundle.get('use_transformer'):
        tokenizer, model = load_transformer(bundle.get('transformer_name'))
        model.load_state_dict(torch.load(args.transformer, map_location='cpu'))
        contexts, _, _ = collect_contexts(chats)
        tr_probs = predict_probabilities(model, tokenizer, contexts)
        probs = blend_weight * tr_probs + (1 - blend_weight) * feat_probs

    with open(args.output, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['chat_id', 'target_price'])
        for chat_id, vertical, start, end in groups:
            target = NONE_LABEL
            if end > start:
                best = max(range(start, end), key=lambda i: probs[i])
                threshold = thresholds.get(vertical, thresholds.get('default', 0.5))
                if probs[best] >= threshold:
                    target = rows[best]['_text']
            writer.writerow([chat_id, target])
    log.info('saved predictions to %s', args.output)


if __name__ == '__main__':
    main()
