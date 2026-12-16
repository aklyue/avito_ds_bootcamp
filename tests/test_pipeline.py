from price_extraction.data import Chat, extract_chat_candidates
from price_extraction.features import build_features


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
