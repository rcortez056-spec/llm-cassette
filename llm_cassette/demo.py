"""A self-contained demo: record, replay, then break a prompt on purpose."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Callable

from .cassette import Cassette, CassetteMismatch


class FakeLiveModel:
    """Stands in for a paid model and counts how often it is called."""

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, prompt: str) -> str:
        self.calls += 1
        if prompt.startswith("classify"):
            return "refund_request"
        return "Hi Ana, your refund is on its way."


def support_flow(model: Callable[[str], str], ticket: str) -> tuple[str, str]:
    """The code under test: two model calls."""
    label = model(f"classify this ticket: {ticket}").strip()
    reply = model(f"draft a reply for a {label}: {ticket}")
    return label, reply


def run(out: Callable[[str], None] = print) -> int:
    ticket = "Refund for order 1042"
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "support.json"

        live = FakeLiveModel()
        with Cassette(path, "record") as cassette:
            first = support_flow(cassette.wrap(live), ticket)
        out("1) Record: run the code against the live model")
        out(f"   live model calls: {live.calls}")
        out(f"   saved {cassette.calls} calls to {path.name}")

        live = FakeLiveModel()
        with Cassette(path, "replay") as cassette:
            second = support_flow(cassette.wrap(live), ticket)
        out("2) Replay: the live model is not called")
        out(f"   live model calls: {live.calls}")
        out(f"   same answers: {'yes' if first == second else 'no'}")

        out("3) Change the ticket, then replay")
        try:
            with Cassette(path, "replay") as cassette:
                support_flow(cassette.wrap(FakeLiveModel()), "Refund for order 1043")
        except CassetteMismatch as exc:
            out(f"   CassetteMismatch: {exc}")
            return 0
        out("   no error was raised")
        return 1
