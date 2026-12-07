"""CLI for Streaming Tool Call JSON Heal."""
import argparse
import json
from dataclasses import asdict
from typing import List, Optional
from .core import StreamingToolCallHealer

_DEMO_CHUNKS = [
    '{"query": "async python',
    ' queue", "filters": {"lang": "py',
    '", "stars": 100}, "dry_run": tr',
    'ue, "tags": ["asyncio", "stream',
    '"], "limit": ',
    '25}',
]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Incrementally heal partial LLM JSON tool-call chunks")
    parser.add_argument("--chunk", action="append", default=[], help="JSON delta chunk (repeatable)")
    parser.add_argument("--dangling-policy", choices=["null", "drop"], default="null", help="Policy for 'key:' without value")
    args = parser.parse_args(argv)

    chunks = args.chunk if args.chunk else _DEMO_CHUNKS
    healer = StreamingToolCallHealer(dangling_value_policy=args.dangling_policy)
    steps = [asdict(healer.feed(c)) for c in chunks]
    print(json.dumps({"steps": steps, "final": steps[-1] if steps else None}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
