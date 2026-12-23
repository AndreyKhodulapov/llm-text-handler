import pytest

from settings import pipeline_debug


@pytest.mark.parametrize(("value", "expected"), [(None, False), ("false", False), (" True ", True)])
def test_pipeline_debug(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv("PIPELINE_DEBUG", raising=False)
    else:
        monkeypatch.setenv("PIPELINE_DEBUG", value)
    assert pipeline_debug() is expected


def test_pipeline_debug_rejects_invalid_value(monkeypatch):
    monkeypatch.setenv("PIPELINE_DEBUG", "invalid")
    with pytest.raises(ValueError, match="PIPELINE_DEBUG"):
        pipeline_debug()
