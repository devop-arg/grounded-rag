"""Shared fixtures: no test reads the configuration files of the machine it runs on."""

from __future__ import annotations

import os

# The paths of every module are resolved at import: the suite always runs
# against this repository, never against an instance set in the shell.
os.environ.pop("GROUNDED_RAG_INSTANCE_DIR", None)

import pytest  # noqa: E402

import generation.config as config_module  # noqa: E402


@pytest.fixture(autouse=True)
def _isolated_from_this_machine(monkeypatch: pytest.MonkeyPatch) -> None:
    """Never open the real ``.env.local`` nor the user env file of this machine."""
    monkeypatch.setattr(config_module, "LOCAL_ENV_FILE", None)
    monkeypatch.setattr(config_module, "ENV_FILE", None)
