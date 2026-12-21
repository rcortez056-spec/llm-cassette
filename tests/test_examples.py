import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from llm_cassette import Cassette, load

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples"


def load_example():
    spec = importlib.util.spec_from_file_location("support_flow", EXAMPLES / "support_flow.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ExampleTest(unittest.TestCase):
    def test_the_committed_cassette_is_valid(self):
        label, entries = load(EXAMPLES / "cassettes" / "support_flow.json")
        self.assertEqual(label, "support flow")
        self.assertEqual(len(entries), 2)

    def test_the_example_test_passes_on_its_own(self):
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT), str(EXAMPLES)]))
        result = subprocess.run(
            [sys.executable, "-W", "error", str(EXAMPLES / "test_support_flow.py")],
            capture_output=True,
            text=True,
            env=env,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_recording_again_gives_the_committed_file(self):
        mod = load_example()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "again.json"
            with Cassette(path, "record", label="support flow") as cas:
                mod.support_flow(cas.wrap(mod.live_model), "Refund for order 1042")
            self.assertEqual(path.read_bytes(), mod.CASSETTE.read_bytes())


if __name__ == "__main__":
    unittest.main()
