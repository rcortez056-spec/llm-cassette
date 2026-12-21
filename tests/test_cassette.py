import json
import os
import threading
import unittest
from unittest import mock

from llm_cassette import (
    Cassette,
    CassetteError,
    CassetteExhausted,
    CassetteFormatError,
    CassetteMismatch,
    CassetteUnused,
    RecordedModelError,
    describe_difference,
    load,
)

from .helpers import CountingModel, TempDirTest, write_cassette


def record(path, prompts, model=None, **kwargs):
    model = model or CountingModel()
    with Cassette(path, "record", **kwargs) as cas:
        call = cas.wrap(model)
        replies = [call(p) for p in prompts]
    return model, replies


class RecordAndReplayTest(TempDirTest):
    def test_replay_returns_the_recorded_replies(self):
        _, recorded = record(self.path, ["a", "b", "c"])
        model = CountingModel()
        with Cassette(self.path, "replay") as cas:
            call = cas.wrap(model)
            replayed = [call(p) for p in ["a", "b", "c"]]
        self.assertEqual(replayed, recorded)

    def test_replay_never_calls_the_model(self):
        record(self.path, ["a", "b"])
        model = CountingModel()
        with Cassette(self.path, "replay") as cas:
            call = cas.wrap(model)
            call("a")
            call("b")
        self.assertEqual(model.calls, 0)

    def test_replay_works_with_no_model_at_all(self):
        record(self.path, ["a"])
        with Cassette(self.path, "replay") as cas:
            self.assertEqual(cas.wrap(None)("a"), "reply to a")

    def test_record_calls_the_model_every_time(self):
        model, _ = record(self.path, ["a", "a", "a"])
        self.assertEqual(model.calls, 3)

    def test_record_runs_again_even_if_a_file_exists(self):
        record(self.path, ["a"])
        model, _ = record(self.path, ["a", "b"])
        self.assertEqual(model.calls, 2)
        self.assertEqual(len(load(self.path)[1]), 2)

    def test_calls_and_recorded_flags(self):
        with Cassette(self.path, "record") as cas:
            cas.wrap(CountingModel())("a")
            self.assertEqual(cas.calls, 1)
            self.assertFalse(cas.recorded)
        self.assertTrue(cas.recorded)
        with Cassette(self.path, "replay") as cas:
            cas.wrap(None)("a")
        self.assertFalse(cas.recorded)
        self.assertEqual(cas.calls, 1)

    def test_a_cassette_object_can_be_used_twice(self):
        cas = Cassette(self.path, "record")
        with cas:
            cas.wrap(CountingModel())("a")
        with cas:
            cas.wrap(CountingModel())("b")
        self.assertEqual([e["prompt"] for e in load(self.path)[1]], ["b"])

    def test_record_creates_missing_folders(self):
        path = self.dir / "deep" / "er" / "c.json"
        record(path, ["a"])
        self.assertTrue(path.exists())


class ModeTest(TempDirTest):
    def test_auto_records_when_there_is_no_file(self):
        model = CountingModel()
        with Cassette(self.path, "auto") as cas:
            cas.wrap(model)("a")
        self.assertEqual(model.calls, 1)
        self.assertTrue(self.path.exists())

    def test_auto_replays_when_the_file_exists(self):
        record(self.path, ["a"])
        model = CountingModel()
        with Cassette(self.path, "auto") as cas:
            cas.wrap(model)("a")
            self.assertEqual(cas.mode, "replay")
        self.assertEqual(model.calls, 0)

    def test_the_default_mode_is_auto(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("LLM_CASSETTE_MODE", None)
            self.assertEqual(Cassette(self.path).requested_mode, "auto")

    def test_the_environment_variable_sets_the_default(self):
        with mock.patch.dict(os.environ, {"LLM_CASSETTE_MODE": "replay"}):
            self.assertEqual(Cassette(self.path).requested_mode, "replay")

    def test_an_explicit_mode_beats_the_environment(self):
        with mock.patch.dict(os.environ, {"LLM_CASSETTE_MODE": "replay"}):
            self.assertEqual(Cassette(self.path, "record").requested_mode, "record")

    def test_an_unknown_mode_is_refused(self):
        with self.assertRaises(ValueError):
            Cassette(self.path, "rewind")
        with mock.patch.dict(os.environ, {"LLM_CASSETTE_MODE": "bogus"}):
            with self.assertRaises(ValueError):
                Cassette(self.path)

    def test_an_unknown_match_is_refused(self):
        with self.assertRaises(ValueError):
            Cassette(self.path, "record", match="fuzzy")

    def test_replay_with_no_file_says_to_record_first(self):
        with self.assertRaises(CassetteFormatError) as ctx:
            with Cassette(self.path, "replay"):
                pass
        self.assertIn("record one first", str(ctx.exception))

    def test_wrap_outside_a_with_block_is_refused(self):
        cas = Cassette(self.path, "record")
        with self.assertRaises(CassetteError):
            cas.wrap(CountingModel())("a")

    def test_calling_after_the_block_is_refused(self):
        with Cassette(self.path, "record") as cas:
            call = cas.wrap(CountingModel())
            call("a")
        with self.assertRaises(CassetteError):
            call("b")

    def test_recording_without_a_model_is_refused(self):
        with self.assertRaises(CassetteError):
            with Cassette(self.path, "record") as cas:
                cas.wrap(None)("a")


class SequenceMatchTest(TempDirTest):
    def setUp(self):
        super().setUp()
        record(self.path, ["first", "second"])

    def test_a_changed_prompt_is_a_mismatch(self):
        with self.assertRaises(CassetteMismatch) as ctx:
            with Cassette(self.path, "replay") as cas:
                cas.wrap(None)("changed")
        text = str(ctx.exception)
        self.assertIn("call 1", text)
        self.assertIn("recorded 'first' but got 'changed'", text)

    def test_the_second_call_is_numbered_correctly(self):
        with self.assertRaises(CassetteMismatch) as ctx:
            with Cassette(self.path, "replay") as cas:
                call = cas.wrap(None)
                call("first")
                call("nope")
        self.assertIn("call 2", str(ctx.exception))

    def test_calls_out_of_order_are_a_mismatch(self):
        with self.assertRaises(CassetteMismatch):
            with Cassette(self.path, "replay") as cas:
                cas.wrap(None)("second")

    def test_extra_calls_are_exhausted(self):
        with self.assertRaises(CassetteExhausted) as ctx:
            with Cassette(self.path, "replay") as cas:
                call = cas.wrap(None)
                call("first")
                call("second")
                call("third")
        self.assertIn("call 3", str(ctx.exception))
        self.assertIn("only holds 2", str(ctx.exception))

    def test_fewer_calls_than_recorded_are_unused(self):
        with self.assertRaises(CassetteUnused) as ctx:
            with Cassette(self.path, "replay") as cas:
                cas.wrap(None)("first")
        self.assertIn("1 of 2", str(ctx.exception))

    def test_unused_calls_can_be_allowed(self):
        with Cassette(self.path, "replay", allow_unused=True) as cas:
            cas.wrap(None)("first")

    def test_unused_does_not_hide_the_real_error(self):
        with self.assertRaises(ZeroDivisionError):
            with Cassette(self.path, "replay") as cas:
                cas.wrap(None)("first")
                1 / 0

    def test_a_mismatch_does_not_add_an_unused_error(self):
        # The mismatch is raised inside the block; the block then exits with
        # that error, so only the mismatch comes out.
        with self.assertRaises(CassetteMismatch):
            with Cassette(self.path, "replay") as cas:
                cas.wrap(None)("wrong")

    def test_a_multi_line_prompt_points_at_the_changed_line(self):
        record(self.path, ["Rules:\nbe kind\nTask: sort"])
        with self.assertRaises(CassetteMismatch) as ctx:
            with Cassette(self.path, "replay") as cas:
                cas.wrap(None)("Rules:\nbe kind\nTask: shuffle")
        self.assertIn("line 3: recorded 'Task: sort' but got 'Task: shuffle'", str(ctx.exception))


class PromptMatchTest(TempDirTest):
    def test_prompts_can_come_in_any_order(self):
        record(self.path, ["a", "b", "c"])
        with Cassette(self.path, "replay", match="prompt") as cas:
            call = cas.wrap(None)
            self.assertEqual(call("c"), "reply to c")
            self.assertEqual(call("a"), "reply to a")
            self.assertEqual(call("b"), "reply to b")

    def test_a_prompt_recorded_twice_replays_twice_in_order(self):
        replies = iter(["one", "two"])
        with Cassette(self.path, "record") as cas:
            call = cas.wrap(lambda prompt: next(replies))
            call("same")
            call("same")
        with Cassette(self.path, "replay", match="prompt") as cas:
            call = cas.wrap(None)
            self.assertEqual(call("same"), "one")
            self.assertEqual(call("same"), "two")
            with self.assertRaises(CassetteMismatch):
                call("same")

    def test_an_unknown_prompt_is_a_mismatch(self):
        record(self.path, ["a"])
        with self.assertRaises(CassetteMismatch) as ctx:
            with Cassette(self.path, "replay", match="prompt") as cas:
                cas.wrap(None)("zzz")
        self.assertIn("matches no recorded prompt", str(ctx.exception))

    def test_unused_still_counts_in_prompt_mode(self):
        record(self.path, ["a", "b"])
        with self.assertRaises(CassetteUnused):
            with Cassette(self.path, "replay", match="prompt") as cas:
                cas.wrap(None)("b")


class ErrorTest(TempDirTest):
    def test_a_recorded_builtin_error_is_replayed_as_that_error(self):
        def flaky(prompt):
            raise TimeoutError("took too long")

        with Cassette(self.path, "record") as cas:
            call = cas.wrap(flaky)
            with self.assertRaises(TimeoutError):
                call("a")
        with Cassette(self.path, "replay") as cas:
            with self.assertRaises(TimeoutError) as ctx:
                cas.wrap(None)("a")
        self.assertEqual(str(ctx.exception), "took too long")

    def test_a_custom_error_is_replayed_as_a_recorded_model_error(self):
        class RateLimit(Exception):
            pass

        def flaky(prompt):
            raise RateLimit("slow down")

        with Cassette(self.path, "record") as cas:
            with self.assertRaises(RateLimit):
                cas.wrap(flaky)("a")
        with Cassette(self.path, "replay") as cas:
            with self.assertRaises(RecordedModelError) as ctx:
                cas.wrap(None)("a")
        self.assertIn("RateLimit", ctx.exception.error_type)
        self.assertEqual(ctx.exception.message, "slow down")

    def test_a_custom_error_named_like_a_builtin_is_not_mistaken_for_it(self):
        class TimeoutError(Exception):
            pass

        def flaky(prompt):
            raise TimeoutError("mine, not the builtin")

        with Cassette(self.path, "record") as cas:
            with self.assertRaises(TimeoutError):
                cas.wrap(flaky)("a")
        with Cassette(self.path, "replay") as cas:
            with self.assertRaises(RecordedModelError) as ctx:
                cas.wrap(None)("a")
        self.assertNotEqual(ctx.exception.error_type, "TimeoutError")

    def test_a_builtin_that_needs_more_arguments_falls_back(self):
        def broken(prompt):
            raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, "bad byte")

        with Cassette(self.path, "record") as cas:
            with self.assertRaises(UnicodeDecodeError):
                cas.wrap(broken)("a")
        with Cassette(self.path, "replay") as cas:
            with self.assertRaises(RecordedModelError) as ctx:
                cas.wrap(None)("a")
        self.assertEqual(ctx.exception.error_type, "UnicodeDecodeError")

    def test_errors_in_the_middle_of_a_run_keep_their_place(self):
        calls = iter(["ok", None, "fine"])

        def sometimes(prompt):
            value = next(calls)
            if value is None:
                raise ConnectionError("dropped")
            return value

        with Cassette(self.path, "record") as cas:
            call = cas.wrap(sometimes)
            call("1")
            with self.assertRaises(ConnectionError):
                call("2")
            call("3")
        with Cassette(self.path, "replay") as cas:
            call = cas.wrap(None)
            self.assertEqual(call("1"), "ok")
            with self.assertRaises(ConnectionError):
                call("2")
            self.assertEqual(call("3"), "fine")

    def test_a_name_outside_builtins_is_never_imported(self):
        write_cassette(
            self.path,
            [{"prompt": "a", "error": {"type": "os.system", "message": "echo hi"}}],
        )
        with Cassette(self.path, "replay") as cas:
            with self.assertRaises(RecordedModelError):
                cas.wrap(None)("a")

    def test_a_builtin_that_is_not_an_error_is_not_raised(self):
        write_cassette(
            self.path,
            [{"prompt": "a", "error": {"type": "print", "message": "x"}}],
        )
        with Cassette(self.path, "replay") as cas:
            with self.assertRaises(RecordedModelError):
                cas.wrap(None)("a")

    def test_base_exceptions_are_not_recorded_or_swallowed(self):
        def stop(prompt):
            raise KeyboardInterrupt()

        with self.assertRaises(KeyboardInterrupt):
            with Cassette(self.path, "record") as cas:
                cas.wrap(stop)("a")
        self.assertFalse(self.path.exists())


class BadValueTest(TempDirTest):
    def test_a_non_string_reply_is_refused_and_not_saved(self):
        with self.assertRaises(TypeError):
            with Cassette(self.path, "record") as cas:
                cas.wrap(lambda p: {"not": "text"})("a")
        self.assertFalse(self.path.exists())

    def test_a_non_string_prompt_is_refused(self):
        with Cassette(self.path, "record") as cas:
            with self.assertRaises(TypeError):
                cas.wrap(CountingModel())(["not", "text"])


class SavingTest(TempDirTest):
    def test_nothing_is_written_if_the_block_fails(self):
        with self.assertRaises(RuntimeError):
            with Cassette(self.path, "record") as cas:
                cas.wrap(CountingModel())("a")
                raise RuntimeError("test failed")
        self.assertFalse(self.path.exists())

    def test_an_old_cassette_survives_a_failed_re_record(self):
        record(self.path, ["keep me"])
        before = self.path.read_bytes()
        with self.assertRaises(RuntimeError):
            with Cassette(self.path, "record") as cas:
                cas.wrap(CountingModel())("other")
                raise RuntimeError("boom")
        self.assertEqual(self.path.read_bytes(), before)

    def test_the_same_run_writes_the_same_bytes(self):
        record(self.path, ["a", "b"], label="x")
        first = self.path.read_bytes()
        record(self.path, ["a", "b"], label="x")
        self.assertEqual(self.path.read_bytes(), first)

    def test_no_temporary_files_are_left_behind(self):
        record(self.path, ["a"])
        self.assertEqual(sorted(p.name for p in self.dir.iterdir()), ["cassette.json"])

    def test_a_failed_write_leaves_no_temporary_file(self):
        blocker = self.dir / "blocker"
        blocker.write_text("a file, not a folder")
        with self.assertRaises(OSError):
            record(blocker / "c.json", ["a"])
        self.assertEqual(sorted(p.name for p in self.dir.iterdir()), ["blocker"])

    def test_a_failed_replace_cleans_up_its_temporary_file(self):
        with mock.patch("llm_cassette.cassette.os.replace", side_effect=OSError("nope")):
            with self.assertRaises(OSError):
                record(self.path, ["a"])
        self.assertEqual(list(self.dir.iterdir()), [])

    def test_the_file_is_plain_readable_json(self):
        record(self.path, ["héllo"], label="demo")
        text = self.path.read_text(encoding="utf-8")
        self.assertIn("héllo", text)
        data = json.loads(text)
        self.assertEqual(data["format"], 1)
        self.assertEqual(data["label"], "demo")
        self.assertEqual(data["entries"][0]["prompt"], "héllo")

    def test_unicode_and_lone_surrogates_round_trip(self):
        prompts = ["日本語 ✓", "bad \ud800 half"]
        _, recorded = record(self.path, prompts)
        with Cassette(self.path, "replay") as cas:
            call = cas.wrap(None)
            self.assertEqual([call(p) for p in prompts], recorded)

    def test_label_is_returned_by_load(self):
        record(self.path, ["a"], label="my run")
        self.assertEqual(load(self.path)[0], "my run")

    def test_no_label_means_none(self):
        record(self.path, ["a"])
        self.assertIsNone(load(self.path)[0])


class RedactTest(TempDirTest):
    @staticmethod
    def scrub(text):
        return text.replace("sk-secret-123", "[KEY]")

    def test_secrets_are_not_written(self):
        record(self.path, ["use key sk-secret-123"], redact=self.scrub)
        self.assertNotIn("sk-secret-123", self.path.read_text(encoding="utf-8"))

    def test_replay_matches_through_the_same_redaction(self):
        record(self.path, ["use key sk-secret-123"], redact=self.scrub)
        with Cassette(self.path, "replay", redact=self.scrub) as cas:
            self.assertEqual(
                cas.wrap(None)("use key sk-secret-123"), "reply to use key [KEY]"
            )

    def test_without_the_redaction_replay_does_not_match(self):
        record(self.path, ["use key sk-secret-123"], redact=self.scrub)
        with self.assertRaises(CassetteMismatch):
            with Cassette(self.path, "replay") as cas:
                cas.wrap(None)("use key sk-secret-123")

    def test_the_live_caller_still_gets_the_real_reply(self):
        model = lambda p: "token sk-secret-123"
        with Cassette(self.path, "record", redact=self.scrub) as cas:
            self.assertEqual(cas.wrap(model)("a"), "token sk-secret-123")
        self.assertEqual(load(self.path)[1][0]["reply"], "token [KEY]")

    def test_error_messages_are_redacted_too(self):
        def failing(prompt):
            raise ValueError("bad key sk-secret-123")

        with Cassette(self.path, "record", redact=self.scrub) as cas:
            with self.assertRaises(ValueError):
                cas.wrap(failing)("a")
        self.assertNotIn("sk-secret-123", self.path.read_text(encoding="utf-8"))


class ThreadTest(TempDirTest):
    def test_calls_from_several_threads_are_all_recorded(self):
        model = CountingModel()
        with Cassette(self.path, "record") as cas:
            call = cas.wrap(model)
            threads = [
                threading.Thread(target=lambda n=n: call(f"p{n}")) for n in range(20)
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        self.assertEqual(model.calls, 20)
        self.assertEqual(len(load(self.path)[1]), 20)


class FormatTest(TempDirTest):
    def bad(self, text):
        self.path.write_text(text, encoding="utf-8")
        with self.assertRaises(CassetteFormatError) as ctx:
            load(self.path)
        return str(ctx.exception)

    def test_a_missing_file(self):
        with self.assertRaises(CassetteFormatError):
            load(self.dir / "nope.json")

    def test_a_folder_is_not_a_cassette(self):
        with self.assertRaises(CassetteFormatError):
            load(self.dir)

    def test_invalid_json(self):
        self.assertIn("not valid JSON", self.bad("{oops"))

    def test_wrong_format_number(self):
        self.assertIn("format 1", self.bad('{"format": 2, "entries": []}'))

    def test_not_an_object(self):
        self.assertIn("format 1", self.bad("[]"))

    def test_entries_must_be_a_list(self):
        self.assertIn("entries", self.bad('{"format": 1, "entries": {}}'))

    def test_label_must_be_text(self):
        self.assertIn("label", self.bad('{"format": 1, "entries": [], "label": 5}'))

    def test_an_entry_that_is_not_an_object(self):
        self.assertIn("call 1", self.bad('{"format": 1, "entries": [5]}'))

    def test_an_entry_with_no_prompt(self):
        self.assertIn("no prompt", self.bad('{"format": 1, "entries": [{"reply": "x"}]}'))

    def test_a_hand_edited_prompt_is_caught(self):
        record(self.path, ["original"])
        data = json.loads(self.path.read_text(encoding="utf-8"))
        data["entries"][0]["prompt"] = "edited"
        self.path.write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaises(CassetteFormatError) as ctx:
            load(self.path)
        self.assertIn("edited by hand", str(ctx.exception))

    def test_an_entry_with_both_reply_and_error(self):
        write_cassette(
            self.path,
            [{"prompt": "a", "reply": "x", "error": {"type": "ValueError", "message": "m"}}],
        )
        with self.assertRaises(CassetteFormatError):
            load(self.path)

    def test_an_entry_with_neither_reply_nor_error(self):
        write_cassette(self.path, [{"prompt": "a"}])
        with self.assertRaises(CassetteFormatError):
            load(self.path)

    def test_a_reply_that_is_not_text(self):
        write_cassette(self.path, [{"prompt": "a", "reply": 5}])
        with self.assertRaises(CassetteFormatError):
            load(self.path)

    def test_an_error_without_a_message(self):
        write_cassette(self.path, [{"prompt": "a", "error": {"type": "ValueError"}}])
        with self.assertRaises(CassetteFormatError):
            load(self.path)

    def test_replies_may_be_edited_by_hand(self):
        record(self.path, ["a"])
        data = json.loads(self.path.read_text(encoding="utf-8"))
        data["entries"][0]["reply"] = "a reply I wrote to test an odd case"
        self.path.write_text(json.dumps(data), encoding="utf-8")
        with Cassette(self.path, "replay") as cas:
            self.assertEqual(cas.wrap(None)("a"), "a reply I wrote to test an odd case")

    def test_a_bad_file_fails_when_replay_starts(self):
        self.path.write_text("{oops", encoding="utf-8")
        with self.assertRaises(CassetteFormatError):
            with Cassette(self.path, "replay"):
                pass


class DescribeDifferenceTest(unittest.TestCase):
    def test_first_different_line(self):
        self.assertEqual(
            describe_difference("a\nb\nc", "a\nB\nc"),
            "line 2: recorded 'b' but got 'B'",
        )

    def test_an_extra_line(self):
        self.assertEqual(
            describe_difference("a", "a\nb"),
            "line 2: recorded (nothing) but got 'b'",
        )

    def test_a_missing_line(self):
        self.assertEqual(
            describe_difference("a\nb", "a"),
            "line 2: recorded 'b' but got (nothing)",
        )

    def test_long_lines_are_shortened(self):
        text = describe_difference("x" * 200, "y" * 200)
        self.assertLess(len(text), 160)
        self.assertIn("...", text)

    def test_identical_text_has_a_fallback(self):
        self.assertEqual(describe_difference("same", "same"), "the prompts differ")


if __name__ == "__main__":
    unittest.main()
