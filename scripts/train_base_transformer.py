import argparse
import logging

import torch
from transformers import BertConfig, BertModel, BertTokenizerFast

from price_extraction.config import (
    BASE_TRANSFORMER_DIR,
    BASE_TRANSFORMER_MAX_LENGTH,
    BASE_TRANSFORMER_PATH,
    DATA_DIR,
    OUTPUT_DIR,
)
from price_extraction.data import read_chats
from price_extraction.inference import build_examples
from price_extraction.train import score_chats, tune_thresholds
from price_extraction.transformer import CandidateTransformer, collect_contexts, predict_probabilities, train_transformer

log = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description='Train Conversational RuBERT candidate ranker')
    parser.add_argument('--train', default=str(DATA_DIR / 'train.csv'))
    parser.add_argument('--val', default=str(DATA_DIR / 'val.csv'))
    parser.add_argument('--model-dir', default=str(BASE_TRANSFORMER_DIR))
    parser.add_argument('--output', default=str(BASE_TRANSFORMER_PATH))
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--max-length', type=int, default=BASE_TRANSFORMER_MAX_LENGTH)
    parser.add_argument('--lr', type=float, default=4e-5)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--seed', type=int, default=42)
    return parser.parse_args()


def main():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    args = parse_args()
    train_chats = read_chats(args.train)
    val_chats = read_chats(args.val)
    val_rows, val_groups = build_examples(val_chats)
    tr_ctx, tr_labels, _ = collect_contexts(train_chats)
    va_ctx, _, _ = collect_contexts(val_chats)

    tokenizer = BertTokenizerFast(vocab=str(BASE_TRANSFORMER_DIR / 'vocab.txt'), do_lower_case=False)
    config = BertConfig.from_json_file(str(BASE_TRANSFORMER_DIR / 'config.json'))
    base = BertModel.from_pretrained(str(args.model_dir), config=config, local_files_only=True)
    for p in base.embeddings.parameters():
        p.requires_grad = False
    for layer in base.encoder.layer[:8]:
        for p in layer.parameters():
            p.requires_grad = False
    if base.pooler is not None:
        for p in base.pooler.parameters():
            p.requires_grad = False
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = CandidateTransformer(base).to(device)
    log.info('device %s trainable params %d', device, sum(p.numel() for p in model.parameters() if p.requires_grad))

    grid = [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8]

    def eval_fn(net):
        probs = predict_probabilities(net, tokenizer, va_ctx, max_length=args.max_length)
        thresholds = tune_thresholds(val_rows, val_groups, probs, grid)
        macro, f1 = score_chats(val_rows, val_groups, probs, thresholds)
        log.info('eval macro=%.4f f1=%s', macro, {k: round(v, 3) for k, v in f1.items()})
        return macro

    model, best = train_transformer(
        model, tokenizer, tr_ctx, tr_labels,
        epochs=args.epochs, lr=args.lr, batch_size=args.batch_size,
        seed=args.seed, max_length=args.max_length, eval_fn=eval_fn, log_fn=log.info)
    log.info('best val macro=%.4f', best)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.output)
    log.info('saved base transformer to %s', args.output)


if __name__ == '__main__':
    main()
