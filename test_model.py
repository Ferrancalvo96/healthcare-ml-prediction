from model import evaluate


def test_evaluation():
    result = evaluate()
    assert 0 <= result['roc_auc'] <= 1
    assert 0 <= result['balanced_accuracy'] <= 1
    assert sum(map(sum, result['confusion_matrix'])) == result['test_size']
    assert len(result['top_coefficients']) == 5
