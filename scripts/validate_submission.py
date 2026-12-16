import argparse
import collections
import csv
from price_extraction.config import ANSWER_PATH, DATA_DIR, NONE_LABEL


def parse_args():
    parser = argparse.ArgumentParser(description='Validate answer.csv against test.csv')
    parser.add_argument('--test', default=str(DATA_DIR / 'test.csv'))
    parser.add_argument('--answer', default=str(ANSWER_PATH))
    return parser.parse_args()


def main():
    args = parse_args()
    test_ids = {}
    with open(args.test, encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f):
            test_ids[row['chat_id']] = row['vertical']
    with open(args.answer, encoding='utf-8', newline='') as f:
        reader = csv.reader(f)
        header = next(reader)
        if header != ['chat_id', 'target_price']:
            raise SystemExit(f'bad header: {header}')
        seen = set()
        pred_by_vertical = collections.Counter()
        total_by_vertical = collections.Counter()
        for line_no, row in enumerate(reader, start=2):
            if len(row) != 2:
                raise SystemExit(f'bad column count at line {line_no}: {row}')
            chat_id, target = row
            if not chat_id or not target:
                raise SystemExit(f'empty value at line {line_no}: {row}')
            if chat_id not in test_ids:
                raise SystemExit(f'unknown chat_id at line {line_no}: {chat_id}')
            if chat_id in seen:
                raise SystemExit(f'duplicate chat_id: {chat_id}')
            seen.add(chat_id)
            vertical = test_ids[chat_id]
            total_by_vertical[vertical] += 1
            if target != NONE_LABEL:
                pred_by_vertical[vertical] += 1
    missing = set(test_ids) - seen
    if missing:
        raise SystemExit(f'missing chat_ids: {len(missing)}')
    print(f'rows: {len(seen)}')
    for vertical in total_by_vertical:
        total = total_by_vertical[vertical]
        pred = pred_by_vertical[vertical]
        print(f'{vertical}: total={total} price_share={pred / total:.3f}')


if __name__ == '__main__':
    main()
