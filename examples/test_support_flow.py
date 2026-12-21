"""A test that replays the committed cassette. It never calls a model."""

import unittest

from llm_cassette import Cassette
from support_flow import CASSETTE, support_flow


class SupportFlowTest(unittest.TestCase):
    def test_flow_replays_the_recording(self):
        with Cassette(CASSETTE, "replay") as cassette:
            label, reply = support_flow(cassette.wrap(None), "Refund for order 1042")
        self.assertEqual(label, "refund_request")
        self.assertIn("refund", reply)


if __name__ == "__main__":
    unittest.main()
