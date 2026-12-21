import json
import tempfile
import unittest
from pathlib import Path


class TempDirTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.path = self.dir / "cassette.json"


class CountingModel:
    """A model that answers from a table and counts its calls."""

    def __init__(self, answers=None):
        self.answers = answers or {}
        self.calls = 0

    def __call__(self, prompt):
        self.calls += 1
        return self.answers.get(prompt, f"reply to {prompt}")


def write_cassette(path, entries, **extra):
    """Write a cassette file by hand, adding prompt hashes."""
    from llm_cassette.cassette import _sha

    fixed = []
    for entry in entries:
        entry = dict(entry)
        entry.setdefault("prompt_sha256", _sha(entry["prompt"]))
        fixed.append(entry)
    data = {"format": 1, "entries": fixed, **extra}
    Path(path).write_text(json.dumps(data), encoding="utf-8")
