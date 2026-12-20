"""Utility helpers for the tgedr_ghragchat package.

This module provides:

- get_config_var: resolve a configuration variable from the environment,
  falling back to a config mapping and then a default value.
"""

import asyncio
import os
from typing import Any


def get_config_var(name: str, default: str | None = None, config: dict[str, Any] | None = None) -> Any | None:  # noqa: ANN401
    """Resolve a configuration variable.

    The value is looked up in the following order:

    1. The environment variable named ``name.upper()``.
    2. The ``config`` mapping using the lowercased ``name`` as key.
    3. The provided ``default`` value.

    Args:
        name: The name of the configuration variable.
        default: The value returned when no other source provides one.
        config: An optional mapping of configuration values.

    Returns:
        The resolved configuration value, or ``default`` if not found.
    """
    env_var: Any | None = os.getenv(name.upper())
    if env_var is not None:
        return env_var

    if config is not None and name.lower() in config:
        return config[name.lower()]

    return default


async def run_sync(fn: Any, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
    """Run a synchronous callable in a separate thread.

    This is a thin async wrapper around :func:`asyncio.to_thread`, allowing
    blocking functions to be awaited without blocking the event loop.

    Args:
        fn: The synchronous callable to execute.
        *args: Positional arguments passed to ``fn``.
        **kwargs: Keyword arguments passed to ``fn``.

    Returns:
        The value returned by ``fn``.
    """
    return await asyncio.to_thread(fn, *args, **kwargs)
