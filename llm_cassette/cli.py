"""Command line: show, check and diff cassette files, and run the demo."""

from __future__ import annotations

import argparse
import sys
from typing import Sequence

from .cassette import CassetteError, _short, load


def _entry_line(entry: dict) -> str:
    if "error" in entry:
        err = entry["error"]
        return f"error: {err['type']}: {_short(err['message'], 50)}"
    return f"reply:  {_short(entry['reply'], 60)}"


def cmd_show(args: argparse.Namespace) -> int:
    label, entries = load(args.file)
    head = f"{args.file}: {len(entries)} call{'s' if len(entries) != 1 else ''}"
    if label:
        head += f" ({label})"
    print(head)
    for n, entry in enumerate(entries, 1):
        print(f"{n}) prompt: {_short(entry['prompt'], 60)}")
        print(f"   {_entry_line(entry)}")
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    _, entries = load(args.file)
    print(f"OK: {len(entries)} call{'s' if len(entries) != 1 else ''}")
    return 0


def cmd_diff(args: argparse.Namespace) -> int:
    _, a = load(args.first)
    _, b = load(args.second)
    differing = []
    for i in range(min(len(a), len(b))):
        x, y = a[i], b[i]
        if x["prompt"] != y["prompt"]:
            differing.append(f"call {i + 1}: the prompts differ")
        elif x.get("reply") != y.get("reply") or x.get("error") != y.get("error"):
            differing.append(f"call {i + 1}: the replies differ")
    if len(a) != len(b):
        differing.append(f"{args.first} has {len(a)} calls, {args.second} has {len(b)}")
    if not differing:
        print("same")
        return 0
    for line in differing:
        print(line)
    return 1


def cmd_demo(args: argparse.Namespace) -> int:
    from .demo import run

    return run()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llm-cassette", description="Inspect recorded model calls."
    )
    sub = parser.add_subparsers(dest="command", required=True)
    show = sub.add_parser("show", help="list the calls in a cassette")
    show.add_argument("file")
    show.set_defaults(func=cmd_show)
    check = sub.add_parser("check", help="check that a cassette file is valid")
    check.add_argument("file")
    check.set_defaults(func=cmd_check)
    diff = sub.add_parser("diff", help="compare two cassettes call by call")
    diff.add_argument("first")
    diff.add_argument("second")
    diff.set_defaults(func=cmd_diff)
    demo = sub.add_parser("demo", help="record, replay and break a prompt on purpose")
    demo.set_defaults(func=cmd_demo)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except CassetteError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
