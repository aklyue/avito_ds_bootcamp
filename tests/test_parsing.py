from price_extraction.parsing import extract_candidates, parse_num


def texts(text):
    return [c['text'] for c in extract_candidates(text)]


def test_basic_thousands_word():
    cands = extract_candidates('За 12 тысяч заберу.')
    assert cands[0]['text'] == '12 тысяч'
    assert cands[0]['value'] == 12000


def test_maximum_phrase():
    cands = extract_candidates('Ну максимум 13 тысяч.')
    assert [c['text'] for c in cands] == ['13 тысяч']


def test_glued_k_and_comma():
    cands = extract_candidates('За 12,5к заберу')
    assert cands[0]['text'] == '12,5к'
    assert cands[0]['value'] == 12500


def test_spaced_thousands_with_currency():
    cands = extract_candidates('Готов купить за 1 500 000 руб.')
    assert cands[0]['text'] == '1 500 000 руб'
    assert cands[0]['value'] == 1500000


def test_compound_million():
    cands = extract_candidates('А за миллион 300 можно?')
    assert len(cands) == 1
    assert cands[0]['text'] == 'миллион 300'
    assert cands[0]['value'] == 1300000


def test_emoji_escape_masked():
    cands = extract_candidates('Добрый \\uD83C\\uDF38 200 заберу')
    assert [c['text'] for c in cands] == ['200']


def test_tag_masked():
    cands = extract_candidates('<PHONE-#2> 5000')
    assert [c['text'] for c in cands] == ['5000']


def test_word_numbers():
    assert texts('Готов отдать за пятьсот тысяч рублей') == ['пятьсот тысяч рублей']
    assert texts('Уложусь в тысячу рублей') == ['тысячу рублей']
    assert texts('Максимум шесть сотен') == ['шесть сотен']
    assert texts('За миллион отдам') == ['миллион']
    assert texts('Даю полмиллиона рублей') == ['полмиллиона рублей']


def test_reversed_thousand():
    cands = extract_candidates('Хотелось бы в тысяч 5 уложиться')
    assert cands[0]['text'] == 'тысяч 5'
    assert cands[0]['value'] == 5000


def test_parse_num_variants():
    assert parse_num('12,5') == 12.5
    assert parse_num('1 000 000') == 1000000
    assert parse_num('1.500.000') == 1500000
    assert parse_num('7000') == 7000


def test_empty_text():
    assert extract_candidates('') == []


def test_zero_value():
    cands = extract_candidates('За 0')
    assert len(cands) == 1
    assert cands[0]['text'] == '0'
    assert cands[0]['value'] == 0


def test_negative_number_does_not_crash():
    cands = extract_candidates('-5')
    assert cands[0]['text'] == '5'
    assert cands[0]['value'] == 5


def test_range_upper_bound_available():
    cands = extract_candidates('В пределах 10-12к возьму')
    texts = [c['text'] for c in cands]
    assert '12к' in texts
    assert max(c['value'] for c in cands) == 12000


def test_stop_words_trimmed():
    assert texts('За 12 тысяч') == ['12 тысяч']
    assert texts('До 12 тысяч') == ['12 тысяч']
    assert texts('Максимум 13 тысяч') == ['13 тысяч']
    assert texts('За 12 тысяч?') == ['12 тысяч']


def test_word_number_with_question():
    assert texts('Максимум пять тысяч?') == ['пять тысяч']


def test_apostrophe_thousands():
    cands = extract_candidates('За 1’850 готовы рассмотреть?')
    assert cands[0]['text'] == '1’850'
    assert cands[0]['value'] == 1850


def test_number_first_compound():
    assert texts('Наличкой 1 млн 50') == ['1 млн 50']
    cands = extract_candidates('Наличкой 1 млн 50')
    assert cands[0]['value'] == 1050000
    cands2 = extract_candidates('Отдам за 4млн 900 т')
    assert cands2[0]['text'] == '4млн 900 т'
    assert cands2[0]['value'] == 4900000


def test_typo_unit_tish():
    cands = extract_candidates('За 300 тиш готов забрать')
    assert cands[0]['text'] == '300 тиш'
    assert cands[0]['value'] == 300000
