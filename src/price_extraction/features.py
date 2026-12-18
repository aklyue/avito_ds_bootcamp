from __future__ import annotations

import collections
import math
import re

from .config import VERTICALS
from .parsing import extract_candidates, mask_text

BEFORE_PATTERNS = {
    'b_za': re.compile(r'(?:^|[^\wа-яё])за\s+$', re.I),
    'b_do': re.compile(r'(?:^|[^\wа-яё])до\s+$', re.I),
    'b_max': re.compile(r'максим|потолок|крайн|не более|не выше|не больше', re.I),
    'b_budget': re.compile(r'бюджет|рассчит|располага|наличн|нахожу|на руках|есть\s+только|у меня\s+(?:есть|всего)|всего', re.I),
    'b_price_word': re.compile(r'цен[аыу]|стоимост|стоит|стоить', re.I),
    'b_offer_verb': re.compile(r'предлаг|готов|возьм|забер|купл|плач|дам|отда|приеду|рассмотр|устроит|соглас', re.I),
    'b_discount': re.compile(r'скидк|дешевл|уступи|сброс|снизить|снизи', re.I),
    'b_torg': re.compile(r'торг', re.I),
    'b_delivery': re.compile(r'доставк|достав', re.I),
    'b_approx': re.compile(r'примерно|около|район|где-то|порядка|в пределах|типа|ну\s*$', re.I),
    'b_za_any': re.compile(r'(?:^|[^\wа-яё])за\s+[^\d]{0,12}$', re.I),
    'b_po': re.compile(r'(?:^|[^\wа-яё])по\s+$', re.I),
    'b_can': re.compile(r'может|можно|отдадите|продадите|договоримся|реально', re.I),
    'b_third_party': re.compile(r'наш[её]л|найд|видел|видела|у конкурент|в другом|в других|фирм|магазин|сайт|в интернет|на авито|в сервисе|мне сказали|сказали|такие же|такую же|аналог|по сравнению|в объявлени|дром|озон|перекуп', re.I),
    'b_budget_long': re.compile(r'бюджет|рассчитыва|рассчитыв|располага|уложит|потолок|максимум|минимум', re.I),
    'b_za_token': re.compile(r'(?:^|[^\wа-яё])за\s+$', re.I),
    'b_seller_role': re.compile(r'(?:^|[^\wа-яё])(?:отдам|отдаю|продам|продаю|продаётся|продается|уступлю|куплена|покупала|заказывала)(?:[^\wа-яё]|$)', re.I),
}

PREV_AGE_RE = re.compile(r'сколько\s+(?:вам\s+|тебе\s+)?лет|возраст|год\s+рожд', re.I)
PREV_PARAMS_RE = re.compile(r'дюйм|диагонал|размер|марк|модел|объ[её]м|мощност|площад|метраж|пробег|какой\s+(?:размер|объ[её]м|мощност)', re.I)
PREV_THIRD_PARTY_RE = re.compile(r'дром|озон|авито|магазин|сайт|конкурент|предлагали|перекуп|на рынке|в объявлени|у других', re.I)

AFTER_PATTERNS = {
    'a_month': re.compile(r'^\s*[^\d]{0,3}(?:в месяц|в мес|/мес|месяц|ежемесяч)', re.I),
    'a_day': re.compile(r'^\s*[^\d]{0,3}(?:в сутки|в день|/сут|сутки|/день|в час|/час|за час|за день|за сутки)', re.I),
    'a_area': re.compile(r'^\s*[^\d]{0,3}(?:за\s*кв|за\s*м2|за\s*м²|за\s*метр|за\s*квадрат|за\s*сот|за\s*1\s*кв|/м2|/кв|за\s*куб|/м)', re.I),
    'a_person': re.compile(r'^\s*[^\d]{0,3}(?:за\s*человек|за\s*шт|за\s*штук|/чел|на\s*человек)', re.I),
    'a_year': re.compile(r'^\s*[^\d]{0,3}(?:г\.|год|года|лет|г\b|году)', re.I),
    'a_percent': re.compile(r'^\s*%|^\s*процент', re.I),
    'a_discount': re.compile(r'^\s*[^\d]{0,3}скидк', re.I),
    'a_delivery': re.compile(r'^\s*[^\d]{0,3}доставк', re.I),
    'a_nds': re.compile(r'^\s*[^\d]{0,3}(?:ндс|нал\b|налич)', re.I),
    'a_question': re.compile(r'^\s*\?'),
    'a_comma_more': re.compile(r'^\s*(?:,|и)\s*тыс'),
    'a_km': re.compile(r'^\s*[^\d]{0,3}(?:км|кг|см|мм|л\.с\.|лс\b|литр)', re.I),
    'a_floor': re.compile(r'^\s*(?:этаж|комн|комнат|кв\b)', re.I),
    'a_period': re.compile(r'^\s*(?:сек|мин|час|дн|дней|недел|месяц|год)'),
    'a_glued_letter': re.compile(r'^\s*[а-яёa-z]'),
    'a_delivery_price': re.compile(r'^\s*[^\d]{0,20}(?:доставк|пересыл|отправк)', re.I),
    'a_third_party': re.compile(r'^\s*[^\d]{0,20}(?:наш[её]л|найд|видел|у конкурент|в магазин|на сайте)', re.I),
    'a_nds_long': re.compile(r'^\s*[^\d]{0,25}(?:без\s+ндс|по\s+бн|по\s+безнал|налом|наличн)', re.I),
}

SELLER_QUESTION_RE = re.compile(
    r'бюджет|сколько\s+(?:вы\s+)?готов|какая\s+(?:у\s+вас\s+)?цена|за\s+сколько|'
    r'какую\s+цену|сколько\s+предлаг|ваше\s+предложен|сколько\s+дадите|сколько\s+хотите|'
    r'сколько\s+можете|сколько\s+рассчитыва|какая\s+сумма|на\s+какую\s+сумму|'
    r'какова\s+цена|какие\s+условия|сколько\s+стоит', re.I)


def build_features(chat, candidates) -> list[dict]:
    buyer_msgs = [i for i, m in enumerate(chat.payload) if not m['side']]
    seller_msgs = [i for i, m in enumerate(chat.payload) if m['side']]
    seller_text_all = '\n'.join(chat.payload[i]['text'] for i in seller_msgs)
    buyer_text_all = '\n'.join(chat.payload[i]['text'] for i in buyer_msgs)

    seller_vals = []
    for i in seller_msgs:
        for c in extract_candidates(chat.payload[i]['text']):
            seller_vals.append(c['value'])

    vals = [c.value for c in candidates]
    max_val = max(vals) if vals else 1.0
    sum_val = sum(vals) if vals else 1.0
    n_buyer = len(buyer_msgs)
    has_price_question = bool(re.search(r'торг|скидк|цен[аыу]|отдад|продад|сколько', buyer_text_all, re.I))
    s_min = min(seller_vals) if seller_vals else 0
    s_max = max(seller_vals) if seller_vals else 0

    text_counts = collections.Counter(c.text for c in candidates)
    val_counts = collections.Counter(round(c.value, 4) for c in candidates)
    buyer_msg_index_map = {mi: k for k, mi in enumerate(buyer_msgs)}
    after_budget_question = set()
    prev_seller_text = {}
    for mi in range(len(chat.payload)):
        if chat.payload[mi]['side']:
            continue
        for prev in range(mi - 1, max(-1, mi - 3), -1):
            if not chat.payload[prev]['side']:
                continue
            prev_text = chat.payload[prev]['text']
            prev_seller_text[mi] = prev_text
            if SELLER_QUESTION_RE.search(prev_text):
                after_budget_question.add(mi)
            break

    out = []
    for ci, c in enumerate(candidates):
        msg = chat.payload[c.msg_idx]['text']
        masked = mask_text(msg)
        before = masked[max(0, c.start - 30):c.start]
        before60 = masked[max(0, c.start - 60):c.start]
        after = masked[c.end:c.end + 30]
        val = c.value
        vlog = math.log10(max(val, 1e-6))
        larger = sorted(v for v in vals if v > val + 1e-6)
        f = {}
        f['vlog'] = vlog
        f['has_unit'] = 1.0 if c.has_unit else 0.0
        f['is_comp'] = 1.0 if c.is_comp else 0.0
        f['is_word'] = 1.0 if getattr(c, 'is_word', False) else 0.0
        f['n_larger'] = float(len(larger))
        f['log_gap_next'] = math.log10(larger[0] / max(val, 1e-6)) if larger else 0.0
        f['after_budget_question'] = 1.0 if c.msg_idx in after_budget_question else 0.0
        prev_text = prev_seller_text.get(c.msg_idx, '')
        f['prev_asks_age'] = 1.0 if prev_text and PREV_AGE_RE.search(prev_text) else 0.0
        f['prev_asks_params'] = 1.0 if prev_text and PREV_PARAMS_RE.search(prev_text) else 0.0
        f['prev_third_party'] = 1.0 if prev_text and PREV_THIRD_PARTY_RE.search(prev_text) else 0.0
        f['is_short_msg'] = 1.0 if len(masked.strip()) <= 16 else 0.0
        f['b_seller_role'] = 1.0 if BEFORE_PATTERNS['b_seller_role'].search(masked) else 0.0
        f['b_budget_long'] = 1.0 if BEFORE_PATTERNS['b_budget_long'].search(before60) else 0.0
        f['digit_count'] = float(sum(ch.isdigit() for ch in (c.num or c.text)))
        f['has_sep'] = 1.0 if re.search(r'\d[ \u00a0.,]\d', c.text) else 0.0
        f['has_decimal'] = 1.0 if re.search(r'\d[.,]\d{1,2}(?!\d)', c.text) else 0.0
        f['text_len'] = float(len(c.text))
        f['is_max_val'] = 1.0 if val >= max_val - 1e-6 else 0.0
        f['log_ratio_max'] = math.log10(max(val, 1e-6) / max(max_val, 1e-6))
        f['share_sum'] = val / max(sum_val, 1e-6)
        f['val_count'] = float(val_counts[round(val, 4)])
        f['text_count'] = float(text_counts[c.text])
        f['in_seller_text'] = 1.0 if c.text in seller_text_all else 0.0
        f['in_seller_value'] = 1.0 if any(abs(val - sv) <= 1e-6 * max(1, abs(val)) for sv in seller_vals) else 0.0
        f['log_ratio_smax'] = math.log10(max(val, 1e-6) / max(s_max, 1e-6)) if s_max > 0 else 0.0
        f['log_ratio_smin'] = math.log10(max(val, 1e-6) / max(s_min, 1e-6)) if s_min > 0 else 0.0
        bidx = buyer_msg_index_map.get(c.msg_idx, 0)
        f['msg_idx_frac'] = bidx / max(1, n_buyer - 1) if n_buyer > 1 else 0.0
        f['is_first_msg'] = 1.0 if bidx == 0 else 0.0
        f['is_last_msg'] = 1.0 if bidx == n_buyer - 1 else 0.0
        f['pos_in_msg'] = c.start / max(1, len(masked))
        f['msg_len'] = float(len(masked))
        f['msg_has_q'] = 1.0 if '?' in msg else 0.0
        f['year_like'] = 1.0 if 1900 <= val <= 2030 else 0.0
        f['next_colon'] = 1.0 if after.startswith(':') else 0.0
        f['prev_colon'] = 1.0 if before.endswith(':') else 0.0
        f['prev_digit'] = 1.0 if before.endswith(tuple('0123456789')) else 0.0
        f['unit_none'] = 1.0 if not c.has_unit else 0.0
        unit_low = (c.unit or '').lower()
        f['unit_scale3'] = 1.0 if re.search(r'тыс|тыщ|тыч|тысяч|т\.?\s?р|тр|т$|т\b|к$|к\b|кк', unit_low) and not re.search(r'млн|мл|мил|лям|миллион|млрд', unit_low) else 0.0
        f['unit_scale6'] = 1.0 if re.search(r'млн|мл|мил|лям|миллион|миллиард|млрд', unit_low) else 0.0
        f['unit_cur'] = 1.0 if re.search(r'руб|р$|р\b|рэ|₽|\$|€|доллар|бакс|нал', unit_low) else 0.0
        f['unit_k'] = 1.0 if re.match(r'^кк?$', unit_low.strip()) else 0.0
        f['unit_t'] = 1.0 if re.match(r'^т\.?$', unit_low.strip()) else 0.0
        f['unit_m'] = 1.0 if re.match(r'^(?:м\.?|мл)$', unit_low.strip()) else 0.0
        for name, pat in BEFORE_PATTERNS.items():
            f[name] = 1.0 if pat.search(before) else 0.0
        for name, pat in AFTER_PATTERNS.items():
            f[name] = 1.0 if pat.search(after) else 0.0
        prev_tok = re.search(r'([\wа-яё]+)\s*$', before)
        f['prev_za'] = 1.0 if prev_tok and prev_tok.group(1).lower() == 'за' else 0.0
        f['prev_do'] = 1.0 if prev_tok and prev_tok.group(1).lower() in ('до', 'максимум', 'максим', 'потолок') else 0.0
        f['prev_po'] = 1.0 if prev_tok and prev_tok.group(1).lower() == 'по' else 0.0
        f['prev_about'] = 1.0 if prev_tok and prev_tok.group(1).lower() in ('около', 'примерно', 'районе', 'порядка') else 0.0
        f['n_cands'] = float(len(candidates))
        f['n_buyer_msgs'] = float(n_buyer)
        f['n_seller_msgs'] = float(len(seller_msgs))
        f['buyer_text_len'] = float(len(buyer_text_all))
        f['has_price_question'] = 1.0 if has_price_question else 0.0
        for v in VERTICALS:
            f[f'vert_{v}'] = 1.0 if chat.vertical == v else 0.0
        f['_text'] = c.text
        f['_value'] = val
        f['_idx'] = ci
        out.append(f)
    return out
