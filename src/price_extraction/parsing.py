from __future__ import annotations

import re


def parse_num(s: str) -> float | None:
    s = s.replace('\u00a0', ' ').replace('\u202f', ' ').strip()
    s2 = s.replace(' ', '').replace('’', '').replace("'", '')
    if '.' in s2 and ',' in s2:
        if s2.rfind('.') > s2.rfind(','):
            s2 = s2.replace(',', '')
        else:
            s2 = s2.replace('.', '').replace(',', '.')
    elif ',' in s2:
        if s2.count(',') == 1:
            a, b = s2.split(',')
            if len(b) == 3 and len(a) <= 3:
                s2 = a + b
            else:
                s2 = a + '.' + b
        else:
            s2 = s2.replace(',', '')
    elif '.' in s2:
        if s2.count('.') == 1:
            a, b = s2.split('.')
            if len(b) == 3 and len(a) <= 4:
                s2 = a + b
            else:
                s2 = a + '.' + b
        else:
            s2 = s2.replace('.', '')
    try:
        return float(s2)
    except ValueError:
        return None


S3_RE = re.compile(r'^(?:кк|к(?![а-яёa-z])|k(?![a-z])|тысяч\w*|тысч|тыс(?![а-яёa-z])|тыщ\w*|тыч|тиш|ты|тч|тым|тисич|тисч|тисяч|тыр|тысяч|т\.?\s?р|тр|т\.?(?![а-яёa-z]))')
S6_RE = re.compile(r'^(?:млрд|миллиард\w*|млн|мл|милл\w*|мил\.?|миллион\w*|милион\w*|лям\w*|лимона?|лимон|м(?![а-яёa-z])|л(?![а-яёa-z]))')


def unit_multiplier(unit: str | None = None) -> float:
    if not unit:
        return 1.0
    u = unit.lower().replace(' ', '').replace('\u00a0', '')
    if u.startswith('кк'):
        return 1e6
    if re.match(r'^млрд|^миллиард', u):
        return 1e9
    if S3_RE.match(u):
        return 1e3
    if S6_RE.match(u):
        return 1e6
    return 1.0


NUM_PAT = r'(?:\d{1,4}[ \u00a0]\d{3}(?:[ \u00a0]\d{3})*(?:[.,]\d+)?|\d{1,3}(?:[.,]\d{3})+(?:[.,]\d+)?|\d{1,3}[’\']\d{3}(?:[.,]\d+)?|\d+(?:[.,]\d+)?)'

SC = r'(?:тысяч[аиу]?|тысяч|тыщ[аиь]?|тысч|тыс\.?|тыч|тиш|тыр|тисич|тысяч|тисч|тым|тч|ты|т\.\s?р\.?|т\.?\s?руб\.?|т\.\s?р|тр|т\.|т|млрд\.?|млн\.?|миллион[аов]*|милион[аов]*|мил\.?|милл\.?|мл\.?|мл|лям[аов]*|лимона?|м\.|м|кк|к|k)'
CUR_WORD = r'(?:рублей|рубля|рубль|рубле|руб\.?|рэ|р\.|р|доллар[аов]*|бакс[аов]*|у\.?е\.?|нал|дирхам\w*|е)'
CUR_SYM = r'(?:₽|\$|€)'
SEP = r'[\s.]{0,2}'
UNIT_PAT = rf'(?:{SC}(?![\wа-яё])(?:{SEP}(?:{CUR_WORD}(?![\wа-яё])|{CUR_SYM}))?|{CUR_WORD}(?![\wа-яё])|{CUR_SYM})'

COMP_TAIL = r'\d{1,3}(?:\s?(?:тысяч[аиу]?|тыс\.?|т\.?\s?р\.?|тр|т|к))?(?:[\s.]{0,2}(?:рублей|рубля|рубль|руб\.?|р\.?|₽))?'
COMP_PAT = (
    r'(?:'
    r'(?<![\wа-яё])(?:миллион[аов]*|милион[аов]*|млн\.?|мл\.?|мил\.?|лям[аов]*|миллиард[аов]*|млрд)\s*' + COMP_TAIL +
    r'|(?<![\wа-яё])(?:м|л)\s+' + COMP_TAIL +
    r'|(?<![\wа-яё])(?:тысяч[аиу]?|тыс\.?|тыщ[аи]?)\s+' + COMP_TAIL +
    r')'
)
COMP_NUM_PAT = (
    r'(?:\d{1,3}(?:[.,]\d+)?\s?(?:миллион[аов]*|милион[аов]*|млрд|млн\.?|мл\.?|мил\.?|лям[аов]*|м|л)(?![\wа-яё])\s+'
    + COMP_TAIL + r')'
)

CAND_RE = re.compile(
    r'(?<!\d)(?:(?P<compnum>' + COMP_NUM_PAT + r')|(?P<comp>' + COMP_PAT + r')|(?P<num>' + NUM_PAT + r')(?:\s?(?P<unit>' + UNIT_PAT + r'))?)',
    re.IGNORECASE | re.UNICODE,
)

_EMOJI_ESC = re.compile(r'\\u[dD][89abAB][0-9a-fA-F]{2}(?:\\u[dD][c-fC-F][0-9a-fA-F]{2})?|\\u[0-9a-fA-F]{4}')
_TAG = re.compile(r'<[^<>]{0,40}>')
_WORD_RE = re.compile(r'[а-яёa-z]+', re.I)

UNITS_WORD = {
    'ноль': 0, 'нуля': 0, 'один': 1, 'одна': 1, 'одно': 1, 'одну': 1, 'одного': 1, 'одной': 1,
    'два': 2, 'две': 2, 'двух': 2, 'три': 3, 'трех': 3, 'трёх': 3, 'четыре': 4, 'четырех': 4,
    'четырёх': 4, 'пять': 5, 'пяти': 5, 'шесть': 6, 'шести': 6, 'семь': 7, 'семи': 7,
    'восемь': 8, 'восьми': 8, 'девять': 9, 'девяти': 9, 'десять': 10, 'десяти': 10,
    'одиннадцать': 11, 'двенадцать': 12, 'тринадцать': 13, 'четырнадцать': 14,
    'пятнадцать': 15, 'шестнадцать': 16, 'семнадцать': 17, 'восемнадцать': 18, 'девятнадцать': 19,
}
TENS_WORD = {
    'двадцать': 20, 'тридцать': 30, 'сорок': 40, 'пятьдесят': 50, 'шестьдесят': 60,
    'семьдесят': 70, 'восемьдесят': 80, 'девяносто': 90,
}
HUNDREDS_WORD = {
    'сто': 100, 'двести': 200, 'триста': 300, 'четыреста': 400, 'пятьсот': 500,
    'шестьсот': 600, 'семьсот': 700, 'восемьсот': 800, 'девятьсот': 900,
}
SCALES_WORD = {
    'тысяча': 1e3, 'тысячи': 1e3, 'тысяч': 1e3, 'тысячу': 1e3, 'тысячей': 1e3,
    'тыща': 1e3, 'тыщи': 1e3, 'тыщ': 1e3, 'тыщу': 1e3,
    'миллион': 1e6, 'миллиона': 1e6, 'миллионов': 1e6, 'миллионе': 1e6, 'миллионом': 1e6,
    'милион': 1e6, 'милиона': 1e6, 'милионов': 1e6,
    'миллиард': 1e9, 'миллиарда': 1e9, 'миллиардов': 1e9,
    'лям': 1e6, 'ляма': 1e6, 'лямов': 1e6, 'лимон': 1e6, 'лимона': 1e6, 'лимонов': 1e6,
}
HUNDRED_SCALE_WORD = {
    'сотня': 100, 'сотни': 100, 'сотен': 100, 'сотку': 100, 'сотка': 100, 'сотки': 100, 'соток': 100,
}
SPECIAL_WORD = {
    'полмиллиона': 500000, 'полмиллиарда': 500000000, 'полтора': 1.5, 'полторы': 1.5,
    'полтораста': 150, 'полсотни': 50,
}
CURRENCY_WORD_SET = {
    'рублей', 'рубля', 'рубль', 'руб', 'р', 'рэ', 'доллар', 'долларов', 'доллара',
    'доллары', 'баксов', 'бакса', 'бакс', 'баксы', 'уе', 'е',
}
OFFER_CONTEXT_RE = re.compile(
    r'(?:^|[^\wа-яё])(?:за|до|по|максимум|максим|минимум|бюджет|цен[аыуе]|стоимост|стоит|стоить|'
    r'предлага\w*|готов\w*|отдам|отда\w*|возьму|возьм\w*|заберу|забер\w*|купл\w*|плач\w*|'
    r'рассчит\w*|располага\w*|потолок|крайн\w*|наличн\w*|нал|уступ\w*)\s*$',
    re.I,
)


def mask_text(text: str) -> str:
    def repl(m):
        return ' ' * (m.end() - m.start())
    t = _EMOJI_ESC.sub(repl, text)
    t = _TAG.sub(repl, t)
    return t


def parse_compound(s: str) -> float | None:
    m = re.match(
        r'(миллион[аов]*|милион[аов]*|млн\.?|мл\.?|мил\.?|лям[аов]*|миллиард[аов]*|млрд|м|л|тысяч[аиу]?|тыс\.?|тыщ[аи]?)\s*(\d{1,3})'
        r'(?:\s?(тысяч[аиу]?|тыс\.?|т\.?\s?р\.?|тр|т|к))?(?:[\s.]{0,2}(?:рублей|рубля|рубль|руб\.?|р\.?|₽))?',
        s, re.IGNORECASE)
    if not m:
        return None
    big = m.group(1).lower()
    small = float(m.group(2))
    unit3 = m.group(3)
    if re.match(r'^тысяч|^тыс|^тыщ', big):
        return small * 1e3
    bigmult = 1e6
    if re.match(r'^миллиард|^млрд', big):
        bigmult = 1e9
    if unit3:
        smallval = small * 1e3
    elif small < 1000:
        smallval = small * 1e3
    else:
        smallval = small
    return bigmult + smallval


def parse_compound_num(s: str) -> float | None:
    m = re.match(
        r'(\d{1,3}(?:[.,]\d+)?)\s?(миллион[аов]*|милион[аов]*|млрд|млн\.?|мл\.?|мил\.?|лям[аов]*|м|л)\s+'
        r'(\d{1,3})(?:\s?(тысяч[аиу]?|тыс\.?|тиш|т\.?\s?р\.?|тр|т|к))?(?:[\s.]{0,2}(?:рублей|рубля|рубль|руб\.?|р\.?|₽))?',
        s, re.IGNORECASE)
    if not m:
        return None
    base = parse_num(m.group(1))
    if base is None:
        return None
    scale = m.group(2).lower()
    if re.match(r'^миллиард|^млрд', scale):
        mult = 1e9
    elif re.match(r'^миллион|^милион|^млн|^мл$|^мил|^лям|^м$|^л$', scale):
        mult = 1e6
    else:
        mult = 1e6
    tail = float(m.group(3))
    unit3 = m.group(4)
    if unit3 or tail < 1000:
        tail *= 1e3
    return base * mult + tail


def parse_word_run(tokens: list[str]) -> float | None:
    total = 0.0
    group = 0.0
    million_used = False
    for t in tokens:
        if t in SPECIAL_WORD:
            v = SPECIAL_WORD[t]
            if v >= 1000:
                total += v
                if v >= 1e6:
                    million_used = True
            else:
                group += v
        elif t in UNITS_WORD:
            group += UNITS_WORD[t]
        elif t in TENS_WORD:
            group += TENS_WORD[t]
        elif t in HUNDREDS_WORD:
            group += HUNDREDS_WORD[t]
        elif t in HUNDRED_SCALE_WORD:
            group = (group or 1) * HUNDRED_SCALE_WORD[t]
        elif t in SCALES_WORD:
            mult = SCALES_WORD[t]
            total += (group or 1) * mult
            if mult >= 1e6:
                million_used = True
            group = 0
        else:
            return None
    if group:
        if million_used and group < 1000:
            total += group * 1000
        else:
            total += group
    return total


def is_num_word(token: str) -> bool:
    return (token in UNITS_WORD or token in TENS_WORD or token in HUNDREDS_WORD
            or token in SCALES_WORD or token in HUNDRED_SCALE_WORD or token in SPECIAL_WORD)


def extract_word_candidates(text: str, masked: str) -> list[dict]:
    tokens = [(m.group(0).lower(), m.start(), m.end()) for m in _WORD_RE.finditer(masked)]
    out = []
    i = 0
    n = len(tokens)
    while i < n:
        tok = tokens[i][0]
        if not is_num_word(tok):
            i += 1
            continue
        j = i + 1
        while j < n and is_num_word(tokens[j][0]):
            gap = masked[tokens[j - 1][2]:tokens[j][1]]
            if not re.match(r'^[\s\-]+$', gap):
                break
            j += 1
        run = tokens[i:j]
        words = [w for w, _, _ in run]
        start = run[0][1]
        end = run[-1][2]
        val = parse_word_run(words)
        i = j
        if val is None or val <= 0:
            continue
        has_scale = any(w in SCALES_WORD or w in HUNDRED_SCALE_WORD or w in SPECIAL_WORD for w in words)
        has_currency_word = False
        if j < n and tokens[j][0] in CURRENCY_WORD_SET:
            between = masked[tokens[j - 1][2]:tokens[j][1]]
            if re.match(r'^[\s]+$', between):
                end = tokens[j][2]
                has_currency_word = True
                j += 1
                i = j
        before_text = masked[max(0, start - 30):start]
        offer_ctx = bool(OFFER_CONTEXT_RE.search(before_text))
        prev_char = masked[start - 1:start] if start > 0 else ''
        prev_is_digit = prev_char.isdigit()
        if not has_scale and not has_currency_word and not offer_ctx:
            continue
        if prev_is_digit and not has_currency_word:
            continue
        if len(words) == 1 and words[0] in HUNDRED_SCALE_WORD and not offer_ctx:
            continue
        raw = text[start:end]
        stripped = raw.rstrip(' \t\r\n')
        while stripped.endswith('.'):
            stripped = stripped[:-1]
        end = start + len(stripped)
        out.append({
            'start': start,
            'end': end,
            'text': text[start:end],
            'value': float(val),
            'has_unit': has_scale or has_currency_word,
            'is_comp': False,
            'is_word': True,
            'unit': '',
            'num': '',
        })
    return out


def extract_candidates(text: str) -> list[dict]:
    masked = mask_text(text)
    out = []
    for m in CAND_RE.finditer(masked):
        s, e = m.start(), m.end()
        raw = text[s:e]
        stripped = raw.rstrip(' \t\r\n')
        while stripped.endswith('.'):
            stripped = stripped[:-1]
        e = s + len(stripped)
        if e <= s:
            continue
        if m.group('compnum'):
            val = parse_compound_num(m.group('compnum'))
        elif m.group('comp'):
            val = parse_compound(m.group('comp'))
        else:
            num = m.group('num')
            unit = m.group('unit')
            base = parse_num(num)
            if base is None:
                continue
            val = base * (unit_multiplier(unit) if unit else 1.0)
        if val is None:
            continue
        out.append({
            'start': s,
            'end': e,
            'text': text[s:e],
            'value': val,
            'has_unit': bool(m.group('unit')) or bool(m.group('comp')) or bool(m.group('compnum')),
            'is_comp': bool(m.group('comp')) or bool(m.group('compnum')),
            'is_word': False,
            'unit': (m.group('unit') or ''),
            'num': (m.group('num') or ''),
        })
    word_out = extract_word_candidates(text, masked)
    if word_out:
        combined = out + word_out
        combined.sort(key=lambda c: (c['start'], -(c['end'] - c['start'])))
        kept = []
        last_end = -1
        for c in combined:
            if c['start'] < last_end:
                continue
            kept.append(c)
            last_end = c['end']
        return kept
    return out
