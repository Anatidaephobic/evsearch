"""The compiled engine is one program: scheduled runs must start that copy."""

import sys

from evsearch._compiled import compiled_executable


def test_from_source_there_is_no_compiled_program(monkeypatch):
    monkeypatch.delattr(sys, "frozen", raising=False)
    assert compiled_executable() is None


def test_the_compiled_engine_names_itself(monkeypatch):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    assert compiled_executable() == sys.executable
