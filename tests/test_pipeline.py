import numpy as np

from price_extraction.data import Chat, extract_chat_candidates
from price_extraction.features import build_features
from price_extraction.inference import decode_predictions


def make_chat(payload, vertical='Goods', target=None):
    return Chat(chat_id='1', vertical=vertical, payload=payload, target=target)


def test_candidates_only_from_buyer():
    chat = make_chat([
        {'side': False, 'text': 'За 12 тысяч заберу.'},
        {'side': True, 'text': 'Могу за 14.'},
        {'side': False, 'text': 'Ну максимум 13 тысяч.'},
    ])
    cands = extract_chat_candidates(chat)
    assert [c.text for c in cands] == ['12 тысяч', '13 тысяч']


def test_decode_predictions_with_component_weights():
    chat = make_chat([
        {'side': False, 'text': 'За 12 тысяч заберу.'},
        {'side': False, 'text': 'Ну максимум 13 тысяч.'},
    ])
    rows = [
        {'_text': '12 тысяч'},
        {'_text': '13 тысяч'},
    ]
    groups = [(chat, 0, 2)]
    components = {
        'base': np.array([0.2, 0.9], dtype=np.float32),
        'tiny': np.array([0.3, 0.8], dtype=np.float32),
        'feat': np.array([0.1, 0.7], dtype=np.float32),
    }
    weights = {'Goods': {'base': 0.5, 'tiny': 0.3, 'feat': 0.2}}
    preds = decode_predictions(rows, groups, components, {'Goods': 0.5}, weights)
    assert preds == [('1', '13 тысяч')]


def test_decode_predictions_below_threshold_returns_none():
    chat = make_chat([
        {'side': False, 'text': 'За 12 тысяч заберу.'},
    ])
    rows = [{'_text': '12 тысяч'}]
    groups = [(chat, 0, 1)]
    components = {'feat': np.array([0.4], dtype=np.float32)}
    weights = {'Goods': {'feat': 1.0}}
    preds = decode_predictions(rows, groups, components, {'Goods': 0.5}, weights)
    assert preds == [('1', 'NONE')]


def test_chat_without_buyer_messages():
    chat = make_chat([
        {'side': True, 'text': 'Могу за 14.'},
    ])
    assert extract_chat_candidates(chat) == []
    assert build_features(chat, []) == []


def test_chat_with_empty_buyer_message():
    chat = make_chat([
        {'side': False, 'text': ''},
    ])
    assert extract_chat_candidates(chat) == []
    assert build_features(chat, []) == []


def test_features_are_finite():
    chat = make_chat([
        {'side': False, 'text': 'За 12 тысяч заберу.'},
        {'side': True, 'text': 'Могу за 14.'},
        {'side': False, 'text': 'Ну максимум 13 тысяч.'},
    ])
    cands = extract_chat_candidates(chat)
    feats = build_features(chat, cands)
    assert len(feats) == 2
    for f in feats:
        for k, v in f.items():
            if not k.startswith('_'):
                assert isinstance(v, float)
                assert v == v
