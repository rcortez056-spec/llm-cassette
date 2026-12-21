"""The code under test, and a script that records its cassette.

Replace `live_model` with a call to your own LLM, run this file once, and
commit the cassette it writes. The test next to it replays that file.
"""

from pathlib import Path

from llm_cassette import Cassette

CASSETTE = Path(__file__).parent / "cassettes" / "support_flow.json"


def live_model(prompt: str) -> str:
    # Stand-in for a real call, so this example runs without a key.
    if prompt.startswith("classify"):
        return "refund_request"
    return "Hi Ana, your refund is on its way."


def support_flow(model, ticket: str) -> tuple[str, str]:
    label = model(f"classify this ticket: {ticket}").strip()
    reply = model(f"draft a reply for a {label}: {ticket}")
    return label, reply


if __name__ == "__main__":
    with Cassette(CASSETTE, "record", label="support flow") as cassette:
        print(support_flow(cassette.wrap(live_model), "Refund for order 1042"))
    print(f"recorded {cassette.calls} calls to {CASSETTE.name}")
