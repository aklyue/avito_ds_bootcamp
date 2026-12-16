import csv
import json
from dataclasses import dataclass

from .parsing import extract_candidates


@dataclass(frozen=True)
class Chat:
    chat_id: str
    vertical: str
    payload: list
    target: str | None = None


@dataclass(frozen=True)
class Candidate:
    start: int
    end: int
    text: str
    value: float
    has_unit: bool
    is_comp: bool
    is_word: bool
    unit: str
    num: str
    msg_idx: int


def read_chats(path):
    chats = []
    with open(path, encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f):
            chats.append(Chat(
                chat_id=row['chat_id'],
                vertical=row['vertical'],
                payload=json.loads(row['payload']),
                target=row.get('target'),
            ))
    return chats


def extract_chat_candidates(chat):
    candidates = []
    for mi, message in enumerate(chat.payload):
        if message['side']:
            continue
        for c in extract_candidates(message['text']):
            candidates.append(Candidate(
                start=c['start'],
                end=c['end'],
                text=c['text'],
                value=c['value'],
                has_unit=c['has_unit'],
                is_comp=c['is_comp'],
                is_word=c.get('is_word', False),
                unit=c['unit'],
                num=c['num'],
                msg_idx=mi,
            ))
    return candidates
