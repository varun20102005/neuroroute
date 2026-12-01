"""Scaffold import smoke tests."""

import importlib

import pytest


@pytest.mark.parametrize(
    "module_name",
    [
        "neuroroute",
        "neuroroute.config",
        "neuroroute.clients",
        "neuroroute.tracker",
        "neuroroute.signals",
        "neuroroute.router",
        "neuroroute.retrieval",
        "neuroroute.graph",
        "neuroroute.tools",
        "neuroroute.executor",
        "neuroroute.confidence",
        "neuroroute.pipeline",
        "neuroroute.cache",
        "eval",
    ],
)
def test_scaffold_modules_importable(module_name: str) -> None:
    """Every scaffold module from TRD section 3 can be imported."""
    module = importlib.import_module(module_name)
    assert module is not None
