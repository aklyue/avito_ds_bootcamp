import argparse
import logging

from .config import ANSWER_PATH, BASE_TRANSFORMER_PATH, DATA_DIR, DEFAULT_THRESHOLD, MODEL_PATH, TRANSFORMER_PATH
from .data import read_chats
from .inference import build_examples, compute_probabilities, decode_predictions, load_bundle, save_answer

log = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description='Predict buyer prices for test chats')
    parser.add_argument('--data', default=str(DATA_DIR / 'test.csv'))
    parser.add_argument('--model', default=str(MODEL_PATH))
    parser.add_argument('--transformer', default=str(TRANSFORMER_PATH))
    parser.add_argument('--base-transformer', default=str(BASE_TRANSFORMER_PATH))
    parser.add_argument('--output', default=str(ANSWER_PATH))
    parser.add_argument('--threshold', type=float, default=None)
    return parser.parse_args()


def main():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    args = parse_args()
    bundle = load_bundle(args.model)
    thresholds = bundle.get('thresholds', {'default': bundle.get('threshold', DEFAULT_THRESHOLD)})
    if args.threshold is not None:
        thresholds = {'default': args.threshold}

    chats = read_chats(args.data)
    log.info('loaded %d chats', len(chats))
    rows, groups = build_examples(chats)
    probs = compute_probabilities(bundle, chats, rows, args.transformer, args.base_transformer)
    predictions = decode_predictions(rows, groups, probs, thresholds, bundle.get('vertical_weights'))
    save_answer(args.output, predictions)
    log.info('saved predictions to %s', args.output)


if __name__ == '__main__':
    main()
