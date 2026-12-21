"""Record a model's replies once, then replay them in tests.

A cassette wraps any function that takes a prompt string and returns a reply
string. The first run calls the real model and saves every prompt and reply to
a JSON file. Later runs read the file and never call the model.
"""

from __future__ import annotations

import builtins
import hashlib
import json
import os
import tempfile
import threading
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Callable

FORMAT = 1
MODES = ("auto", "record", "replay")
MATCHES = ("sequence", "prompt")
ENV_MODE = "LLM_CASSETTE_MODE"

_ENCODING = {"encoding": "utf-8", "errors": "surrogatepass"}


class CassetteError(Exception):
    """Base class for every error this package raises on its own."""


class CassetteMismatch(CassetteError):
    """A prompt does not match what was recorded."""


class CassetteExhausted(CassetteError):
    """The code made more calls than the cassette holds."""


class CassetteUnused(CassetteError):
    """Recorded calls were never replayed."""


class CassetteFormatError(CassetteError):
    """The cassette file is missing, damaged or edited so it no longer fits."""


class RecordedModelError(CassetteError):
    """The model raised an error when recorded; this stands in for it."""

    def __init__(self, error_type: str, message: str) -> None:
        super().__init__(f"{error_type}: {message}")
        self.error_type = error_type
        self.message = message


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


def _short(text: str, limit: int = 60) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _type_name(exc: BaseException) -> str:
    cls = type(exc)
    if cls.__module__ == "builtins":
        return cls.__name__
    return f"{cls.__module__}.{cls.__qualname__}"


def describe_difference(recorded: str, got: str) -> str:
    """Say where two prompts first differ, by line."""
    a, b = recorded.split("\n"), got.split("\n")
    for i in range(max(len(a), len(b))):
        left = a[i] if i < len(a) else None
        right = b[i] if i < len(b) else None
        if left != right:
            left_text = "(nothing)" if left is None else repr(_short(left))
            right_text = "(nothing)" if right is None else repr(_short(right))
            return f"line {i + 1}: recorded {left_text} but got {right_text}"
    return "the prompts differ"


def load(path: str | os.PathLike[str]) -> tuple[str | None, list[dict[str, Any]]]:
    """Read and check a cassette file. Returns (label, entries)."""
    p = Path(path)
    try:
        text = p.read_text(**_ENCODING)
    except FileNotFoundError:
        raise CassetteFormatError(f"{p}: no such cassette") from None
    except OSError as exc:
        raise CassetteFormatError(f"{p}: cannot read it ({exc.strerror or exc})") from None
    try:
        data = json.loads(text)
    except ValueError as exc:
        raise CassetteFormatError(f"{p}: not valid JSON ({exc})") from None
    if not isinstance(data, dict) or data.get("format") != FORMAT:
        raise CassetteFormatError(f"{p}: not a format {FORMAT} cassette")
    label = data.get("label")
    if label is not None and not isinstance(label, str):
        raise CassetteFormatError(f"{p}: the label must be text")
    entries = data.get("entries")
    if not isinstance(entries, list):
        raise CassetteFormatError(f"{p}: entries must be a list")
    for n, entry in enumerate(entries, 1):
        _check_entry(p, n, entry)
    return label, entries


def _check_entry(p: Path, n: int, entry: Any) -> None:
    where = f"{p}: call {n}"
    if not isinstance(entry, dict):
        raise CassetteFormatError(f"{where} is not an object")
    prompt = entry.get("prompt")
    if not isinstance(prompt, str):
        raise CassetteFormatError(f"{where} has no prompt text")
    if entry.get("prompt_sha256") != _sha(prompt):
        raise CassetteFormatError(
            f"{where}: the prompt does not match its hash (was it edited by hand?)"
        )
    has_reply = "reply" in entry
    has_error = "error" in entry
    if has_reply == has_error:
        raise CassetteFormatError(f"{where} needs exactly one of reply or error")
    if has_reply and not isinstance(entry["reply"], str):
        raise CassetteFormatError(f"{where}: the reply must be text")
    if has_error:
        err = entry["error"]
        if not (
            isinstance(err, dict)
            and isinstance(err.get("type"), str)
            and isinstance(err.get("message"), str)
        ):
            raise CassetteFormatError(f"{where}: the error needs a type and a message")


def _raise_recorded(error: dict[str, str]) -> None:
    name, message = error["type"], error["message"]
    cls = getattr(builtins, name, None) if "." not in name else None
    if isinstance(cls, type) and issubclass(cls, Exception):
        try:
            exc = cls(message)
        except TypeError:
            exc = None
        if exc is not None:
            raise exc
    raise RecordedModelError(name, message)


class Cassette:
    """Record a model's replies to a file, or replay them from it.

    Modes:
      "record"  always call the real model and save the calls on a clean exit
      "replay"  never call the model; fail if a call does not match
      "auto"    replay if the file exists, otherwise record

    The mode argument wins. If it is left out, the LLM_CASSETTE_MODE
    environment variable is used, and then "auto".

    Matching:
      "sequence"  call number N must have the same prompt as recorded call N
      "prompt"    each prompt is looked up by its text, in any order; a prompt
                  recorded twice can be replayed twice
    """

    def __init__(
        self,
        path: str | os.PathLike[str],
        mode: str | None = None,
        *,
        match: str = "sequence",
        redact: Callable[[str], str] | None = None,
        allow_unused: bool = False,
        label: str | None = None,
    ) -> None:
        if mode is None:
            mode = os.environ.get(ENV_MODE) or "auto"
        if mode not in MODES:
            raise ValueError(f"mode must be one of {', '.join(MODES)}, not {mode!r}")
        if match not in MATCHES:
            raise ValueError(f"match must be one of {', '.join(MATCHES)}, not {match!r}")
        self.path = Path(path)
        self.requested_mode = mode
        self.match = match
        self.allow_unused = allow_unused
        self.label = label
        self._redact: Callable[[str], str] = redact or (lambda text: text)
        self._lock = threading.RLock()
        self._active = False
        self.mode = mode
        self.calls = 0
        self.recorded = False
        self._entries: list[dict[str, Any]] = []
        self._next = 0
        self._used = 0
        self._queues: dict[str, deque[int]] = {}

    # -- context manager ----------------------------------------------------

    def __enter__(self) -> "Cassette":
        with self._lock:
            mode = self.requested_mode
            if mode == "auto":
                mode = "replay" if self.path.exists() else "record"
            self.mode = mode
            self.calls = 0
            self.recorded = False
            self._next = 0
            self._used = 0
            self._entries = []
            self._queues = {}
            if mode == "replay":
                if not self.path.exists():
                    raise CassetteFormatError(
                        f"{self.path}: no such cassette; record one first (mode='record')"
                    )
                _, self._entries = load(self.path)
                queues: dict[str, deque[int]] = defaultdict(deque)
                for i, entry in enumerate(self._entries):
                    queues[entry["prompt_sha256"]].append(i)
                self._queues = queues
            self._active = True
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        with self._lock:
            self._active = False
            if exc_type is not None:
                return False
            if self.mode == "record":
                self._write()
                self.recorded = True
            elif not self.allow_unused:
                unused = len(self._entries) - self._used
                if unused:
                    raise CassetteUnused(
                        f"{unused} of {len(self._entries)} recorded calls were never "
                        "replayed; the code now makes fewer calls than when it was "
                        "recorded (pass allow_unused=True to allow this)"
                    )
        return False

    # -- the wrapper --------------------------------------------------------

    def wrap(self, model: Callable[[str], str] | None) -> Callable[[str], str]:
        """Return a function that records or replays calls to `model`.

        When replaying, the model is never called, so None is fine.
        """

        def call(prompt: str) -> str:
            if not isinstance(prompt, str):
                raise TypeError(f"the prompt must be a string, not {type(prompt).__name__}")
            with self._lock:
                if not self._active:
                    raise CassetteError("use the cassette inside a with block")
                self.calls += 1
                if self.mode == "record":
                    return self._record_call(model, prompt)
                return self._replay_call(prompt)

        return call

    def _record_call(self, model: Callable[[str], str] | None, prompt: str) -> str:
        if model is None:
            raise CassetteError("recording needs the real model; wrap(None) only works when replaying")
        shown = self._redact(prompt)
        entry: dict[str, Any] = {"prompt": shown, "prompt_sha256": _sha(shown)}
        try:
            reply = model(prompt)
        except Exception as exc:
            entry["error"] = {"type": _type_name(exc), "message": self._redact(str(exc))}
            self._entries.append(entry)
            raise
        if not isinstance(reply, str):
            raise TypeError(f"the model returned {type(reply).__name__}, not a string")
        entry["reply"] = self._redact(reply)
        self._entries.append(entry)
        return reply

    def _replay_call(self, prompt: str) -> str:
        shown = self._redact(prompt)
        digest = _sha(shown)
        total = len(self._entries)
        if self.match == "sequence":
            index = self._next
            if index >= total:
                raise CassetteExhausted(
                    f"call {self.calls} but the cassette only holds {total}; "
                    "re-record it if the code should make more calls"
                )
            entry = self._entries[index]
            if entry["prompt_sha256"] != digest:
                raise CassetteMismatch(
                    f"call {self.calls} does not match the recording "
                    f"({describe_difference(entry['prompt'], shown)})"
                )
            self._next += 1
        else:
            queue = self._queues.get(digest)
            if not queue:
                raise CassetteMismatch(
                    f"call {self.calls} matches no recorded prompt "
                    f"(it starts {_short(shown, 50)!r})"
                )
            index = queue.popleft()
            entry = self._entries[index]
        self._used += 1
        if "error" in entry:
            _raise_recorded(entry["error"])
        return entry["reply"]

    # -- saving -------------------------------------------------------------

    def _write(self) -> None:
        data: dict[str, Any] = {"format": FORMAT, "entries": self._entries}
        if self.label is not None:
            data["label"] = self.label
        text = json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".cassette-", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", newline="\n", **_ENCODING) as handle:
                handle.write(text)
            os.replace(tmp, self.path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
