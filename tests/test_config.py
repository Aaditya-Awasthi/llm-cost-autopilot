from autopilot.config import Settings


def test_env_variable_overrides_default(monkeypatch):
    monkeypatch.setenv("AUTOPILOT_LOG_LEVEL", "DEBUG")
    assert Settings(_env_file=None).log_level == "DEBUG"