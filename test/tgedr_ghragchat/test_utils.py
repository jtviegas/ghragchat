"""Unit tests for package configuration utilities."""

import pytest

from tgedr_ghragchat.utils import get_config_var


def test_get_config_var_prefers_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """An environment variable overrides config values and defaults."""
    monkeypatch.setenv("APP_SETTING", "from-environment")

    assert get_config_var("app_setting", "default", {"app_setting": "from-config"}) == "from-environment"


def test_get_config_var_uses_config_when_environment_is_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use a matching config entry if no environment variable is set."""
    monkeypatch.delenv("APP_SETTING", raising=False)

    assert get_config_var("app_setting", "default", {"app_setting": "from-config"}) == "from-config"


def test_get_config_var_returns_default_when_unconfigured(monkeypatch: pytest.MonkeyPatch) -> None:
    """Return the default if both environment and config values are absent."""
    monkeypatch.delenv("APP_SETTING", raising=False)

    assert get_config_var("app_setting", "default") == "default"
