from autopilot.features import extract_features


def test_detects_hard_and_simple_words():
    assert extract_features("Design a cache and justify it.").hard_words == 2
    assert extract_features("Convert this date.").simple_words == 1