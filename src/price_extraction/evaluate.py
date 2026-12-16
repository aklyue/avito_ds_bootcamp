import argparse
import csv
import json
import logging

from .config import ANSWER_PATH, DATA_DIR, VERTICALS
from .metrics import evaluate

log = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate predictions against labeled data')
    parser.add_argument('--truth', default=str(DATA_DIR / 'val.csv'))
    parser.add_argument('--pred', default=str(ANSWER_PATH))
    return parser.parse_args()


def main():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    args = parse_args()
    truth = {}
    with open(args.truth, encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f):
            truth[row['chat_id']] = (row['target'], row['vertical'])
    predictions = []
    truths = []
    with open(args.pred, encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f):
            if row['chat_id'] not in truth:
                continue
            target, vertical = truth[row['chat_id']]
            truths.append((target, vertical))
            predictions.append((row['target_price'], vertical))
    result = evaluate(truths, predictions)
    for v in VERTICALS:
        log.info('%s f1=%.4f', v, result['f1'][v])
    log.info('macro_f1=%.4f', result['macro_f1'])


if __name__ == '__main__':
    main()
