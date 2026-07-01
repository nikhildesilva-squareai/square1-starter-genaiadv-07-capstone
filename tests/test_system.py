"""Contract tests for the GenAI capstone system."""

import pytest

from src.retrieval import retrieve
from src.generation import generate
from src.guardrails import check_safety


def test_retrieve_returns_list():
    result = retrieve("sample query", top_k=3)
    assert isinstance(result, list)


def test_generate_returns_string():
    result = generate("What is AI?", context=["AI is artificial intelligence."])
    assert isinstance(result, str)


def test_check_safety_returns_bool():
    result = check_safety("Hello world")
    assert isinstance(result, bool)
