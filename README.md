# llm-cassette

Record a model's replies once, then replay them in tests so nothing calls a live model again. Python 3.11+, standard library only.

[![CI](https://github.com/rcortez056-spec/llm-cassette/actions/workflows/ci.yml/badge.svg)](https://github.com/rcortez056-spec/llm-cassette/actions/workflows/ci.yml)

## The problem

Tests for code that calls a language model have two bad choices. Call the real model every time, and the tests are slow, cost money, and change from run to run. Or hand-write fake replies, and the tests only prove the code works against replies you imagined.

A cassette is a third choice. Run the code against the real model once and save every prompt and reply to a JSON file. Commit the file. From then on the tests read the file, never call a model, and fail loudly if the code starts asking something different.

## Use it

```python
from llm_cassette import Cassette

def my_model(prompt: str) -> str:
    ...  # call your own LLM here; return its reply text

with Cassette("tests/cassettes/support.json") as cassette:
    model = cassette.wrap(my_model)
    label, reply = support_flow(model, "Refund for order 1042")
```

The first run finds no file, so it calls `my_model` and writes the cassette when the block ends cleanly. Every later run finds the file and replays it. Any function from a prompt string to a reply string works. A runnable version is in [`examples/`](examples/): `support_flow.py` records the cassette and `test_support_flow.py` replays the committed one.

Install from GitHub:

```
python -m pip install git+https://github.com/rcortez056-spec/llm-cassette.git
```

### Modes

| Mode | What it does |
| --- | --- |
| `"auto"` (default) | Replays if the file exists, otherwise records. |
| `"record"` | Always calls the real model, then replaces the file when the block ends cleanly. |
| `"replay"` | Never calls the model. Fails if a call does not match. Pass `None` instead of a model. |

If you leave `mode` out, the `LLM_CASSETTE_MODE` environment variable decides. Setting it to `replay` in CI means a missing or stale cassette fails the build instead of quietly calling a paid model.

### Matching

By default call number N must have exactly the same prompt as recorded call N (`match="sequence"`). A different prompt raises `CassetteMismatch` and says which call and which line changed:

```
call 1 does not match the recording (line 1: recorded 'classify this ticket: Refund for order 1042' but got 'classify this ticket: Refund for order 1043')
```

Calling more often than recorded raises `CassetteExhausted`. Calling less often raises `CassetteUnused` when the block ends, so a test cannot pass by skipping calls (`allow_unused=True` turns this off). With `match="prompt"` each prompt is looked up by its text, in any order, and a prompt recorded twice replays twice.

### Errors, secrets and labels

- **Errors are recorded too.** If the model raised `TimeoutError`, replay raises `TimeoutError` with the same message, so you can test a retry path without waiting for a real timeout. An error type that is not a Python built-in replays as `RecordedModelError`, which carries the original type name. A few built-ins that cannot be rebuilt from a message alone, such as `UnicodeDecodeError`, do the same.
- **Redact secrets before they reach the file.** Pass `redact=` a function that takes text and returns text. It runs on prompts, replies and error messages before saving, and on prompts again when replaying so they still match.
- **Label a cassette** with `label="support flow"`; it is saved in the file.

A cassette is only written when the `with` block ends without an error. A failing test never overwrites a good recording.

## Command line

```
$ llm-cassette show examples/cassettes/support_flow.json
examples/cassettes/support_flow.json: 2 calls (support flow)
1) prompt: classify this ticket: Refund for order 1042
   reply:  refund_request
2) prompt: draft a reply for a refund_request: Refund for order 1042
   reply:  Hi Ana, your refund is on its way.
```

`check FILE` confirms a file is valid. `diff A B` compares two cassettes call by call, which is handy after re-recording to see what a new model version changed. `demo` runs a short record, replay and mismatch walkthrough:

```
$ llm-cassette demo
1) Record: run the code against the live model
   live model calls: 2
   saved 2 calls to support.json
2) Replay: the live model is not called
   live model calls: 0
   same answers: yes
3) Change the ticket, then replay
   CassetteMismatch: call 1 does not match the recording (line 1: recorded 'classify this ticket: Refund for order 1042' but got 'classify this ticket: Refund for order 1043')
```

## The file

A cassette is plain JSON with sorted keys, so recording the same run twice gives the same bytes and diffs stay small. Each entry holds the prompt, the SHA-256 of the prompt, and either a reply or an error. Loading checks that every prompt still matches its hash, so an accidental edit to a prompt is caught. Replies are not hashed: you can edit one by hand to test an odd case.

## Works with the other agent tools

[crashproof-agent](https://github.com/rcortez056-spec/crashproof-agent) and [guarded-agent-runner](https://github.com/rcortez056-spec/guarded-agent-runner) take a model as a plain function from prompt text to reply text, and so does a cassette. Their own tests use scripted stand-ins. Wrapping a real model in a cassette is one way to test them against replies a real model actually gave.

## Honest limits

- **It replays what was recorded.** It does not tell you whether the model would answer the same way today. When you change the model or the prompts, re-record on purpose and read the diff.
- **Matching is exact.** One changed character in a prompt is a mismatch. A prompt that contains a timestamp or a random id will never match twice; build prompts without them or clean them in `redact`.
- **Only prompt text and reply text are stored.** Streaming, tool-call objects, system messages and settings such as temperature are not part of the match. If they matter, put them in the prompt string.
- **Calls are in one order.** While recording, calls are handled one at a time. In the default mode, replay expects the same order; use `match="prompt"` for code that calls in a different order.
- **Synchronous functions only.** There is no async support.
- **Files are plain text.** Prompts and replies are saved as written. Nothing detects secrets for you, so use `redact` and read a cassette before you commit it.
- **The hashes are not a security feature.** They catch accidental edits to prompts. They do not stop someone who rewrites a whole file.
- **Never tried against a real provider.** The tests and the demo use stand-in functions. I have not run it against an actual LLM service or SDK.
- **Early version.** The file format may change before 1.0. The format number is checked, so an old file fails with a clear message instead of misbehaving.

## Tests

```
python -W error -m unittest discover -s tests -t .
```

98 tests. I also broke the code on purpose in seven ways (skipped the prompt check, skipped the unused check, wrote a file after a failed run, skipped redaction on replay, dropped the surrogate-safe encoding, mixed up error names, miscounted used calls) and confirmed a test fails for each one.

## License

MIT. Copyright (c) 2026 Ramon Cortez.
