"""Unit tests for file hashing, extension filtering, and filename sanitization."""

import hashlib
import importlib.util
import sys
import tempfile
import types
import unittest
from pathlib import Path

if importlib.util.find_spec("loguru") is None:
    _stub = types.ModuleType("backend.utils.logger")
    _stub.logger = types.SimpleNamespace(
        debug=lambda *a, **k: None,
        info=lambda *a, **k: None,
        warning=lambda *a, **k: None,
        error=lambda *a, **k: None,
    )
    sys.modules.setdefault("backend.utils.logger", _stub)

from backend.utils.file_utils import (
    compute_content_hash,
    compute_file_hash,
    extract_original_filename,
    find_file_by_document_id,
    get_file_size_mb,
    is_allowed_extension,
    sanitize_filename,
)


class FileUtilsTests(unittest.TestCase):
    def test_hashes_match_sha256(self):
        payload = b"local rag test bytes"
        expected = hashlib.sha256(payload).hexdigest()
        self.assertEqual(compute_content_hash(payload), expected)
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp, "doc.txt")
            target.write_bytes(payload)
            self.assertEqual(compute_file_hash(target), expected)
            self.assertGreater(get_file_size_mb(target), 0)

    def test_is_allowed_extension_is_case_insensitive(self):
        allowed = {".pdf", ".docx"}
        self.assertTrue(is_allowed_extension("report.PDF", allowed))
        self.assertTrue(is_allowed_extension("notes.docx", allowed))
        self.assertFalse(is_allowed_extension("script.exe", allowed))

    def test_sanitize_filename_blocks_traversal(self):
        self.assertEqual(sanitize_filename("../../../etc/passwd"), "passwd")
        self.assertEqual(sanitize_filename("..//..//weird..file!.pdf"), "weird.file_.pdf")
        self.assertEqual(sanitize_filename("..."), "document")

    def test_find_and_extract_original_filename(self):
        with tempfile.TemporaryDirectory() as tmp:
            doc_id = "abc123"
            stored = Path(tmp, f"{doc_id}_handbook.pdf")
            stored.write_bytes(b"pdf")
            self.assertEqual(find_file_by_document_id(tmp, doc_id), stored)
            self.assertIsNone(find_file_by_document_id(tmp, "missing"))
            self.assertEqual(extract_original_filename(stored.name, doc_id), "handbook.pdf")
            self.assertEqual(extract_original_filename("other.pdf", doc_id), "other.pdf")
