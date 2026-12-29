"""Unit tests for query normalization and validation."""

import importlib.util
import sys
import types
import unittest

if importlib.util.find_spec("loguru") is None:
    _stub = types.ModuleType("backend.utils.logger")
    _stub.logger = types.SimpleNamespace(
        debug=lambda *a, **k: None,
        info=lambda *a, **k: None,
        warning=lambda *a, **k: None,
        error=lambda *a, **k: None,
    )
    sys.modules.setdefault("backend.utils.logger", _stub)

from backend.utils.query_processor import MAX_QUERY_LENGTH, preprocess_query


class QueryProcessorTests(unittest.TestCase):
    def test_normalizes_whitespace_and_adds_question_mark(self):
        self.assertEqual(preprocess_query("  what   is   RAG  "), "what is RAG?")
        self.assertEqual(preprocess_query("summarize section two"), "summarize section two")
        self.assertEqual(preprocess_query("is this indexed?"), "is this indexed?")

    def test_strips_control_characters(self):
        self.assertEqual(preprocess_query("hello\x00world\x07"), "helloworld")

    def test_rejects_empty_and_too_short_queries(self):
        with self.assertRaises(ValueError):
            preprocess_query("")
        with self.assertRaises(ValueError):
            preprocess_query("  hi  ")

    def test_truncates_overlong_queries(self):
        long_query = "a" * (MAX_QUERY_LENGTH + 250)
        self.assertEqual(len(preprocess_query(long_query)), MAX_QUERY_LENGTH)
