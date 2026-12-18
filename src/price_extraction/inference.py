from __future__ import annotations

import csv
import pickle
from pathlib import Path

import numpy as np
import torch

from .config import BASE_TRANSFORMER_MAX_LENGTH, DEFAULT_THRESHOLD, NONE_LABEL
from .data import extract_chat_candidates
from .features import build_features
from .transformer import collect_contexts, load_local_bert, load_transformer, predict_probabilities


def build_examples(chats: list) -> tuple[list[dict], list[tuple]]:
    rows = []
    groups = []
    for chat in chats:
        candidates = extract_chat_candidates(chat)
        feats = build_features(chat, candidates)
        start = len(rows)
        rows.extend(feats)
        groups.append((chat, start, len(rows)))
    return rows, groups


def to_matrix(rows: list[dict], feat_names: list[str]) -> np.ndarray:
    arr = np.zeros((len(rows), len(feat_names)), dtype=np.float32)
    for i, f in enumerate(rows):
        for j, name in enumerate(feat_names):
            arr[i, j] = f.get(name, 0.0)
    return arr


def load_bundle(path) -> dict:
    with open(path, 'rb') as f:
        return pickle.load(f)


def _feature_probabilities(bundle: dict, rows: list[dict]) -> np.ndarray:
    if not rows:
        return np.array([], dtype=np.float32)
    return bundle['clf'].predict_proba(to_matrix(rows, bundle['feat_names']))[:, 1]


def compute_probability_components(bundle: dict, chats: list, rows: list[dict],
                                   transformer_path, base_transformer_path=None) -> dict:
    components = {'feat': _feature_probabilities(bundle, rows)}
    contexts = None
    if bundle.get('use_transformer'):
        tokenizer, model = load_transformer(bundle.get('transformer_name'))
        model.load_state_dict(torch.load(transformer_path, map_location='cpu'))
        contexts, _, _ = collect_contexts(chats)
        components['tiny'] = predict_probabilities(model, tokenizer, contexts)
    if base_transformer_path and Path(base_transformer_path).exists() and bundle.get('base_transformer_dir'):
        tokenizer, model = load_local_bert(bundle['base_transformer_dir'])
        model.load_state_dict(torch.load(base_transformer_path, map_location='cpu'))
        if contexts is None:
            contexts, _, _ = collect_contexts(chats)
        components['base'] = predict_probabilities(
            model, tokenizer, contexts,
            max_length=bundle.get('base_max_length', BASE_TRANSFORMER_MAX_LENGTH))
    return components


def compute_probabilities(bundle: dict, chats: list, rows: list[dict],
                          transformer_path, base_transformer_path=None):
    if bundle.get('vertical_weights'):
        return compute_probability_components(bundle, chats, rows, transformer_path, base_transformer_path)
    feat_probs = _feature_probabilities(bundle, rows)
    if not bundle.get('use_transformer'):
        return feat_probs
    tokenizer, model = load_transformer(bundle.get('transformer_name'))
    model.load_state_dict(torch.load(transformer_path, map_location='cpu'))
    contexts, _, _ = collect_contexts(chats)
    tr_probs = predict_probabilities(model, tokenizer, contexts)
    blend = bundle['blend_weight']
    return blend * tr_probs + (1 - blend) * feat_probs


def _combine_components(components: dict, weights: dict) -> np.ndarray:
    combined = None
    for name, weight in weights.items():
        if not weight or name not in components:
            continue
        part = weight * components[name]
        combined = part if combined is None else combined + part
    if combined is None:
        return np.zeros_like(components['feat'])
    return combined


def decode_predictions(rows: list[dict], groups: list[tuple], probabilities, thresholds: dict,
                       vertical_weights=None) -> list[tuple[str, str]]:
    predictions = []
    for chat, start, end in groups:
        target = NONE_LABEL
        if end > start:
            if isinstance(probabilities, dict):
                weights = (vertical_weights or {}).get(chat.vertical, {'feat': 1.0})
                probs = _combine_components(probabilities, weights)
            else:
                probs = probabilities
            best = max(range(start, end), key=lambda i: probs[i])
            threshold = thresholds.get(chat.vertical, thresholds.get('default', DEFAULT_THRESHOLD))
            if probs[best] >= threshold:
                target = rows[best]['_text']
        predictions.append((chat.chat_id, target))
    return predictions


def save_answer(path, predictions: list[tuple[str, str]]) -> None:
    with open(path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['chat_id', 'target_price'])
        writer.writerows(predictions)
