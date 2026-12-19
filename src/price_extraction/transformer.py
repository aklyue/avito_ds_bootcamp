from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer, BertConfig, BertModel, BertTokenizerFast

from .config import CONTEXT_WINDOW, NONE_LABEL, TRANSFORMER_MAX_LENGTH, TRANSFORMER_NAME
from .data import extract_chat_candidates


def build_context(message: str, start: int, end: int, prev_message: str = '', next_message: str = '') -> str:
    left = message[max(0, start - CONTEXT_WINDOW):start]
    span = message[start:end]
    right = message[end:end + CONTEXT_WINDOW]
    parts = []
    if prev_message:
        parts.append(prev_message[-80:])
    parts.append(left + ' «' + span + '» ' + right)
    if next_message:
        parts.append(next_message[:60])
    return ' | '.join(parts)


def collect_contexts(chats):
    contexts = []
    labels = []
    groups = []
    for chat in chats:
        candidates = extract_chat_candidates(chat)
        start = len(contexts)
        for c in candidates:
            msg = chat.payload[c.msg_idx]['text']
            prev_msg = chat.payload[c.msg_idx - 1]['text'] if c.msg_idx > 0 else ''
            next_msg = chat.payload[c.msg_idx + 1]['text'] if c.msg_idx + 1 < len(chat.payload) else ''
            contexts.append(build_context(msg, c.start, c.end, prev_msg, next_msg))
            label = 1 if (chat.target and chat.target != NONE_LABEL and c.text == chat.target) else 0
            labels.append(label)
        groups.append((chat, start, len(contexts), candidates))
    return contexts, np.array(labels, dtype=np.float32), groups


class CandidateTransformer(torch.nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.drop = torch.nn.Dropout(0.1)
        self.head = torch.nn.Linear(base.config.hidden_size, 1)

    def forward(self, input_ids, attention_mask):
        out = self.base(input_ids=input_ids, attention_mask=attention_mask)
        hidden = out.last_hidden_state
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
        return self.head(self.drop(pooled)).squeeze(-1)


def load_transformer(model_name=TRANSFORMER_NAME):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    base = AutoModel.from_pretrained(model_name)
    return tokenizer, CandidateTransformer(base)


def load_local_bert(model_dir) -> tuple:
    path = Path(model_dir)
    tokenizer = BertTokenizerFast(vocab=str(path / 'vocab.txt'), do_lower_case=False)
    config = BertConfig.from_json_file(str(path / 'config.json'))
    base = BertModel.from_pretrained(str(path), config=config, local_files_only=True)
    return tokenizer, CandidateTransformer(base)


def make_length_batches(texts, batch_size, rng=None):
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    batches = [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
    if rng is not None:
        rng.shuffle(batches)
    return batches


def encode_batch(tokenizer, texts, max_length=TRANSFORMER_MAX_LENGTH):
    return tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors='pt',
    )


def predict_probabilities(model, tokenizer, contexts, batch_size=128, max_length=TRANSFORMER_MAX_LENGTH):
    model.eval()
    device = next(model.parameters()).device
    probs = np.zeros(len(contexts), dtype=np.float32)
    batches = make_length_batches(contexts, batch_size)
    with torch.no_grad():
        for batch_idx in batches:
            texts = [contexts[i] for i in batch_idx]
            enc = encode_batch(tokenizer, texts, max_length=max_length)
            logits = model(enc['input_ids'].to(device), enc['attention_mask'].to(device))
            values = torch.sigmoid(logits).cpu().numpy()
            for i, v in zip(batch_idx, values):
                probs[i] = v
    return probs


def train_transformer(model, tokenizer, contexts, labels, epochs=3, lr=4e-5, batch_size=64,
                      seed=42, max_length=TRANSFORMER_MAX_LENGTH, eval_fn=None, log_fn=print):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    device = next(model.parameters()).device
    pos = float(labels.sum())
    neg = float(len(labels) - pos)
    pos_weight = torch.tensor([neg / max(1.0, pos)], device=device)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    best_state = None
    best_score = -1.0
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        batches = make_length_batches(contexts, batch_size, rng=rng)
        for step, batch_idx in enumerate(batches):
            texts = [contexts[i] for i in batch_idx]
            enc = encode_batch(tokenizer, texts, max_length=max_length)
            ys = torch.tensor([labels[i] for i in batch_idx], dtype=torch.float32, device=device)
            optimizer.zero_grad()
            logits = model(enc['input_ids'].to(device), enc['attention_mask'].to(device))
            loss = loss_fn(logits, ys)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(ys)
            if step % 50 == 0:
                log_fn(f'epoch {epoch} step {step}/{len(batches)} loss {float(loss.detach()):.4f}')
        log_fn(f'epoch {epoch} mean_loss {total_loss / max(1, len(labels)):.4f}')
        if eval_fn is not None:
            score = eval_fn(model)
            log_fn(f'epoch {epoch} eval_score {score:.4f}')
            if score > best_score:
                best_score = score
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_score
