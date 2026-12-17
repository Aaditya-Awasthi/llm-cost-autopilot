import pytest
from pydantic import ValidationError

from autopilot.dataset import load_dataset


def test_rejects_unknown_tier(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text('prompt,tier\n"hello",5\n', encoding="utf-8")
    with pytest.raises(ValidationError):
        load_dataset(path)