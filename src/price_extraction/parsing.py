import re


def parse_num(s):
    s = s.replace('\u00a0', ' ').replace('\u202f', ' ').strip()
    s2 = s.replace(' ', '')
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


S3_RE = re.compile(r'^(?:кк|к(?![а-яёa-z])|k(?![a-z])|тысяч\w*|тысч|тыс(?![а-яёa-z])|тыщ\w*|тыч|ты|тч|тым|тисич|тисч|тисяч|тыр|тысяч|т\.?\s?р|тр|т\.?(?![а-яёa-z]))')
S6_RE = re.compile(r'^(?:млрд|миллиард\w*|млн|мл|милл\w*|мил\.?|миллион\w*|милион\w*|лям\w*|лимона?|лимон|м(?![а-яёa-z])|л(?![а-яёa-z]))')


def unit_multiplier(unit):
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


NUM_PAT = r'(?:\d{1,4}[ \u00a0]\d{3}(?:[ \u00a0]\d{3})*(?:[.,]\d+)?|\d{1,3}(?:[.,]\d{3})+(?:[.,]\d+)?|\d+(?:[.,]\d+)?)'

SC = r'(?:тысяч[аиу]?|тысяч|тыщ[аиь]?|тысч|тыс\.?|тыч|тыр|тисич|тисяч|тисч|тым|тч|ты|т\.\s?р\.?|т\.?\s?руб\.?|т\.\s?р|тр|т\.|т|млрд\.?|млн\.?|миллион[аов]*|милион[аов]*|мил\.?|милл\.?|мл\.?|мл|лям[аов]*|лимона?|м\.|м|кк|к|k)'
CUR_WORD = r'(?:рублей|рубля|рубль|рубле|руб\.?|рэ|р\.|р|доллар[аов]*|бакс[аов]*|у\.?е\.?|нал|дирхам\w*|е)'
CUR_SYM = r'(?:₽|\$|€)'
SEP = r'[\s.]{0,2}'
UNIT_PAT = rf'(?:{SC}(?![\wа-яё])(?:{SEP}(?:{CUR_WORD}(?![\wа-яё])|{CUR_SYM}))?|{CUR_WORD}(?![\wа-яё])|{CUR_SYM})'

COMP_PAT = (
    r'(?:(?<![\wа-яё])(?:миллион[аов]*|милион[аов]*|млн\.?|мл\.?|мил\.?|лям[аов]*|миллиард[аов]*|млрд)'
    r'\s*\d{1,3}(?:\s?(?:тысяч[аиу]?|тыс\.?|т\.?\s?р\.?|тр|т|к))?(?:[\s.]{0,2}(?:рублей|рубля|рубль|руб\.?|р\.?|₽))?'
    r'|(?<![\wа-яё])(?:м|л)\s+\d{1,3}(?:\s?(?:тысяч[аиу]?|тыс\.?|т\.?\s?р\.?|тр|т|к))?(?:[\s.]{0,2}(?:рублей|рубля|рубль|руб\.?|р\.?|₽))?)'
)

CAND_RE = re.compile(
    r'(?<!\d)(?:(?P<comp>' + COMP_PAT + r')|(?P<num>' + NUM_PAT + r')(?:\s?(?P<unit>' + UNIT_PAT + r'))?)',
    re.IGNORECASE | re.UNICODE,
)

_EMOJI_ESC = re.compile(r'\\u[dD][89abAB][0-9a-fA-F]{2}(?:\\u[dD][c-fC-F][0-9a-fA-F]{2})?|\\u[0-9a-fA-F]{4}')
_TAG = re.compile(r'<[^<>]{0,40}>')


def mask_text(text):
    def repl(m):
        return ' ' * (m.end() - m.start())
    t = _EMOJI_ESC.sub(repl, text)
    t = _TAG.sub(repl, t)
    return t


def parse_compound(s):
    m = re.match(
        r'(миллион[аов]*|милион[аов]*|млн\.?|мл\.?|мил\.?|лям[аов]*|миллиард[аов]*|млрд|м|л)\s*(\d{1,3})'
        r'(?:\s?(тысяч[аиу]?|тыс\.?|т\.?\s?р\.?|тр|т|к))?(?:[\s.]{0,2}(?:рублей|рубля|рубль|руб\.?|р\.?|₽))?',
        s, re.IGNORECASE)
    if not m:
        return None
    big = m.group(1).lower()
    small = float(m.group(2))
    unit3 = m.group(3)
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


def extract_candidates(text):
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
        if m.group('comp'):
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
            'has_unit': bool(m.group('unit')) or bool(m.group('comp')),
            'is_comp': bool(m.group('comp')),
            'unit': (m.group('unit') or ''),
            'num': (m.group('num') or ''),
        })
    return out
