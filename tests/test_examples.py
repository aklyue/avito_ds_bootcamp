import numpy as np

from price_extraction.config import EXAMPLE_CHATS_PATH, EXAMPLE_TEST_PATH
from price_extraction.data import extract_chat_candidates, read_chats
from price_extraction.inference import build_examples, decode_predictions, to_matrix


def test_sample_chats_file():
    chats = read_chats(EXAMPLE_CHATS_PATH)
    assert len(chats) == 8
    targets = [c.target for c in chats]
    assert 'NONE' in targets
    assert any(t and t != 'NONE' for t in targets)
    for chat in chats:
        cands = extract_chat_candidates(chat)
        if chat.chat_id == 's001':
            assert [c.text for c in cands] == ['12 тысяч', '13 тысяч']
        if chat.chat_id == 's007':
            assert [c.text for c in cands] == ['пятьсот тысяч рублей']


def test_sample_test_file_without_target():
    chats = read_chats(EXAMPLE_TEST_PATH)
    assert len(chats) == 4
    assert all(c.target is None for c in chats)


def test_sample_pipeline_smoke():
    chats = read_chats(EXAMPLE_CHATS_PATH)
    rows, groups = build_examples(chats)
    assert rows
    assert len(groups) == len(chats)
    names = [k for k in rows[0].keys() if not k.startswith('_')]
    matrix = to_matrix(rows, names)
    assert matrix.shape == (len(rows), len(names))
    probs = np.ones(len(rows), dtype=np.float32)
    predictions = dict(decode_predictions(rows, groups, probs, {'default': 0.5}))
    assert len(predictions) == len(chats)
    assert predictions['s001'] in {'12 тысяч', '13 тысяч'}
    assert predictions['s003'] == 'NONE'
    assert predictions['s008'] == 'NONE'
