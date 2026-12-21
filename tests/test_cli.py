import contextlib
import io
import os
import subprocess
import sys
import unittest
from pathlib import Path

from llm_cassette.cli import main

from .helpers import CountingModel, TempDirTest, write_cassette

ROOT = Path(__file__).resolve().parent.parent


def run(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = main(list(argv))
        except SystemExit as exc:
            code = exc.code
    return code, out.getvalue(), err.getvalue()


class CliTest(TempDirTest):
    def setUp(self):
        super().setUp()
        from llm_cassette import Cassette

        with Cassette(self.path, "record", label="support") as cas:
            call = cas.wrap(CountingModel({"p1": "answer one"}))
            call("p1")
            call("p2\nwith  extra   space")

    def test_show_lists_every_call(self):
        code, out, _ = run("show", str(self.path))
        self.assertEqual(code, 0)
        lines = out.splitlines()
        self.assertEqual(lines[0], f"{self.path}: 2 calls (support)")
        self.assertEqual(lines[1], "1) prompt: p1")
        self.assertEqual(lines[2], "   reply:  answer one")
        self.assertEqual(lines[3], "2) prompt: p2 with extra space")

    def test_show_one_call_is_singular(self):
        write_cassette(self.dir / "one.json", [{"prompt": "a", "reply": "b"}])
        _, out, _ = run("show", str(self.dir / "one.json"))
        self.assertTrue(out.startswith(f"{self.dir / 'one.json'}: 1 call\n"))

    def test_show_marks_recorded_errors(self):
        write_cassette(
            self.dir / "e.json",
            [{"prompt": "a", "error": {"type": "TimeoutError", "message": "slow"}}],
        )
        _, out, _ = run("show", str(self.dir / "e.json"))
        self.assertIn("error: TimeoutError: slow", out)

    def test_show_shortens_long_text(self):
        write_cassette(self.dir / "l.json", [{"prompt": "x" * 200, "reply": "y" * 200}])
        _, out, _ = run("show", str(self.dir / "l.json"))
        self.assertTrue(all(len(line) < 90 for line in out.splitlines()))
        self.assertIn("...", out)

    def test_check_ok(self):
        code, out, _ = run("check", str(self.path))
        self.assertEqual((code, out), (0, "OK: 2 calls\n"))

    def test_check_a_bad_file_fails_with_a_message(self):
        bad = self.dir / "bad.json"
        bad.write_text("{oops", encoding="utf-8")
        code, out, err = run("check", str(bad))
        self.assertEqual(code, 1)
        self.assertEqual(out, "")
        self.assertIn("not valid JSON", err)

    def test_check_a_missing_file_fails(self):
        code, _, err = run("check", str(self.dir / "nope.json"))
        self.assertEqual(code, 1)
        self.assertIn("no such cassette", err)

    def test_diff_of_a_file_with_itself_is_same(self):
        code, out, _ = run("diff", str(self.path), str(self.path))
        self.assertEqual((code, out), (0, "same\n"))

    def test_diff_names_the_calls_that_differ(self):
        other = self.dir / "other.json"
        write_cassette(
            other,
            [
                {"prompt": "p1", "reply": "a different answer"},
                {"prompt": "changed", "reply": "x"},
            ],
        )
        code, out, _ = run("diff", str(self.path), str(other))
        self.assertEqual(code, 1)
        self.assertIn("call 1: the replies differ", out)
        self.assertIn("call 2: the prompts differ", out)

    def test_diff_reports_different_lengths(self):
        other = self.dir / "short.json"
        write_cassette(other, [{"prompt": "p1", "reply": "answer one"}])
        code, out, _ = run("diff", str(self.path), str(other))
        self.assertEqual(code, 1)
        self.assertIn("has 2 calls", out)
        self.assertIn("has 1", out)

    def test_diff_catches_an_error_swapped_for_a_reply(self):
        other = self.dir / "err.json"
        write_cassette(
            other,
            [
                {"prompt": "p1", "error": {"type": "TimeoutError", "message": "m"}},
                {"prompt": "p2\nwith  extra   space", "reply": "reply to p2\nwith  extra   space"},
            ],
        )
        code, out, _ = run("diff", str(self.path), str(other))
        self.assertEqual(code, 1)
        self.assertIn("call 1: the replies differ", out)

    def test_no_command_is_a_usage_error(self):
        code, _, err = run()
        self.assertEqual(code, 2)
        self.assertIn("usage", err)

    def test_the_package_runs_as_a_module(self):
        env = dict(os.environ, PYTHONPATH=str(ROOT))
        result = subprocess.run(
            [sys.executable, "-m", "llm_cassette", "check", str(self.path)],
            capture_output=True,
            text=True,
            env=env,
            cwd=self.dir,
        )
        self.assertEqual((result.returncode, result.stdout), (0, "OK: 2 calls\n"))


if __name__ == "__main__":
    unittest.main()
