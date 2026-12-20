from autopilot.comparison import ModelResult, choose_best


def test_prefers_faster_model_when_accuracy_is_close():
    slow = ModelResult(name="slow", train_accuracy=1, cv_accuracy=0.90, latency_ms=50)
    fast = ModelResult(name="fast", train_accuracy=1, cv_accuracy=0.88, latency_ms=1)
    assert choose_best([slow, fast]).name == "fast"