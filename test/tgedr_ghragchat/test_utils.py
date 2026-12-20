"""Unit tests for package configuration utilities."""

import pytest

from tgedr_ghragchat.utils import get_config_var, run_sync


@pytest.fixture
def anyio_backend() -> str:
    """Use asyncio for async utility tests."""
    return "asyncio"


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


@pytest.mark.anyio
async def test_run_sync_executes_callable_in_thread() -> None:
    """Run a sync callable off the event loop and return its result."""
    assert await run_sync(lambda a, b: a + b, 2, 3) == 5
    assert await run_sync(str.upper, "abc") == "ABC"
