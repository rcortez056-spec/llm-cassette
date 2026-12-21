import contextlib
import io
import unittest

from llm_cassette.cli import main
from llm_cassette.demo import FakeLiveModel, run, support_flow

EXPECTED = [
    "1) Record: run the code against the live model",
    "   live model calls: 2",
    "   saved 2 calls to support.json",
    "2) Replay: the live model is not called",
    "   live model calls: 0",
    "   same answers: yes",
    "3) Change the ticket, then replay",
    "   CassetteMismatch: call 1 does not match the recording "
    "(line 1: recorded 'classify this ticket: Refund for order 1042' "
    "but got 'classify this ticket: Refund for order 1043')",
]


class DemoTest(unittest.TestCase):
    def test_the_demo_output_is_fixed(self):
        lines = []
        self.assertEqual(run(lines.append), 0)
        self.assertEqual(lines, EXPECTED)

    def test_the_demo_runs_from_the_command_line(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(main(["demo"]), 0)
        self.assertIn("live model calls: 0", out.getvalue())

    def test_the_flow_makes_two_calls(self):
        model = FakeLiveModel()
        label, reply = support_flow(model, "Refund for order 1")
        self.assertEqual(model.calls, 2)
        self.assertEqual(label, "refund_request")
        self.assertIn("refund", reply)


if __name__ == "__main__":
    unittest.main()
