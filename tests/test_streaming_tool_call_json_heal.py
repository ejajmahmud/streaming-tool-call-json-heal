import contextlib
import io
import json
import unittest
from streaming_tool_call_json_heal import (
    StreamingToolCallHealer,
    ToolCallStreamRouter,
    heal_partial_json,
)
from streaming_tool_call_json_heal.cli import main


class TestStreamingToolCallJSONHeal(unittest.TestCase):
    def test_heals_unclosed_string_and_nested_objects(self):
        res = heal_partial_json('{"city": "San Fran', )
        self.assertFalse(res.is_complete)
        self.assertTrue(res.healed)
        self.assertEqual(res.parsed, {"city": "San Fran"})
        self.assertEqual(res.finalized_keys, [])
        self.assertEqual(res.speculative_keys, ["city"])

    def test_handles_trailing_escape_inside_unclosed_string(self):
        res = heal_partial_json('{"path": "C:\\\\Users\\\\\\')
        self.assertIsNotNone(res.parsed)
        self.assertIn("path", res.parsed)
        self.assertIn("strip_trailing_escape", res.repairs_applied)

    def test_completes_partial_literals_and_numbers(self):
        self.assertEqual(heal_partial_json('{"ok": tr').parsed, {"ok": True})
        self.assertEqual(heal_partial_json('{"ok": fal').parsed, {"ok": False})
        self.assertEqual(heal_partial_json('{"ok": nul').parsed, {"ok": None})
        self.assertEqual(heal_partial_json('{"score": 12.').parsed, {"score": 12.0})

    def test_tracks_finalized_vs_speculative_keys_incrementally(self):
        healer = StreamingToolCallHealer()
        r1 = healer.feed('{"query": "llm", "lim')
        self.assertEqual(r1.parsed, {"query": "llm"})
        self.assertEqual(r1.finalized_keys, ["query"])
        self.assertEqual(r1.speculative_keys, [])

        r2 = healer.feed('it": ')
        self.assertEqual(r2.parsed, {"query": "llm", "limit": None})
        self.assertEqual(r2.finalized_keys, ["query"])
        self.assertEqual(r2.speculative_keys, ["limit"])

        r3 = healer.feed('10}')
        self.assertTrue(r3.is_complete)
        self.assertFalse(r3.healed)
        self.assertEqual(r3.parsed, {"query": "llm", "limit": 10})
        self.assertEqual(r3.finalized_keys, ["query", "limit"])
        self.assertEqual(r3.speculative_keys, [])

    def test_multiplexed_router_isolates_concurrent_tool_calls(self):
        router = ToolCallStreamRouter()
        a = router.feed("call_1", '{"x": [1, 2,')
        b = router.feed("call_2", '{"name": "search"')
        self.assertEqual(a.parsed, {"x": [1, 2]})
        self.assertEqual(b.parsed, {"name": "search"})

    def test_cli_processes_chunk_stream(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = main([])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertTrue(data["final"]["is_complete"])
        self.assertEqual(data["final"]["parsed"]["limit"], 25)
