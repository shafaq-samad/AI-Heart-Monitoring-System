from src.evaluate import evaluate


def test_majority_answer_has_high_accuracy_and_low_macro_f1():
    y_true = [0] * 90 + [2] * 10
    result = evaluate(y_true, [0] * 100)
    assert result["accuracy"] == 0.9
    assert result["per_class"]["V"]["sensitivity"] == 0
    assert result["macro_f1"] < 0.2
    assert result["confusion"][2][0] == 10
