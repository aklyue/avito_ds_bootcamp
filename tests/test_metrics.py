from price_extraction.metrics import evaluate


def test_goods_example_from_task():
    truths = [
        ('13 тысяч', 'Goods'),
        ('NONE', 'Goods'),
        ('8.5к', 'Goods'),
        ('шесть сотен', 'Goods'),
        ('NONE', 'Goods'),
    ]
    predictions = [
        ('13 тысяч', 'Goods'),
        ('1 лям', 'Goods'),
        ('8к', 'Goods'),
        ('NONE', 'Goods'),
        ('NONE', 'Goods'),
    ]
    result = evaluate(truths, predictions)
    assert abs(result['f1']['Goods'] - 1 / 3) < 1e-9


def test_both_none_does_not_count():
    truths = [('NONE', 'Goods'), ('NONE', 'Goods')]
    predictions = [('NONE', 'Goods'), ('NONE', 'Goods')]
    result = evaluate(truths, predictions)
    assert result['f1']['Goods'] == 0.0
