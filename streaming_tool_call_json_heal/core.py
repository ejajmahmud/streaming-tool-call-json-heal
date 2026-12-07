"""Incrementally parses and heals partial streaming LLM JSON tool-call arguments."""
import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class HealParseResult:
    """Result of incrementally healing and parsing a partial tool-call JSON buffer."""

    raw_buffer: str
    healed_json: str
    parsed: Any
    is_complete: bool
    healed: bool
    repairs_applied: List[str] = field(default_factory=list)
    finalized_keys: List[str] = field(default_factory=list)
    speculative_keys: List[str] = field(default_factory=list)
    error: Optional[str] = None


def _scan_json_state(buf: str) -> Dict[str, Any]:
    """Single-pass lexical scan tracking containers, strings, and top-level object keys."""
    stack: List[str] = []
    in_string = False
    escape_next = False
    string_start = -1

    # Top-level object key state tracking (depth 1 == inside root '{...}')
    expecting_key = False
    current_top_key: Optional[str] = None
    top_key_has_colon = False
    top_key_has_value = False
    finalized_keys: List[str] = []
    seen_keys: set = set()

    i = 0
    n = len(buf)
    while i < n:
        ch = buf[i]
        if in_string:
            if escape_next:
                escape_next = False
            elif ch == "\\":
                escape_next = True
            elif ch == '"':
                in_string = False
                raw_str = buf[string_start + 1 : i]
                # Decode string safely if it was a top-level key
                if len(stack) == 1 and stack[0] == "{" and expecting_key:
                    try:
                        decoded_key = json.loads(buf[string_start : i + 1])
                    except Exception:
                        decoded_key = raw_str
                    current_top_key = str(decoded_key)
                    expecting_key = False
                    top_key_has_colon = False
                    top_key_has_value = False
                elif len(stack) == 1 and stack[0] == "{" and top_key_has_colon:
                    top_key_has_value = True
            i += 1
            continue

        if ch in (" ", "\t", "\r", "\n"):
            i += 1
            continue

        if ch == '"':
            in_string = True
            string_start = i
            if len(stack) == 1 and stack[0] == "{" and top_key_has_colon:
                top_key_has_value = True
            i += 1
            continue

        if ch == "{":
            if len(stack) == 1 and stack[0] == "{" and top_key_has_colon:
                top_key_has_value = True
            stack.append("{")
            if len(stack) == 1:
                expecting_key = True
                current_top_key = None
                top_key_has_colon = False
                top_key_has_value = False
        elif ch == "[":
            if len(stack) == 1 and stack[0] == "{" and top_key_has_colon:
                top_key_has_value = True
            stack.append("[")
        elif ch == "}":
            if len(stack) == 1 and stack[0] == "{" and current_top_key is not None and top_key_has_value:
                if current_top_key not in seen_keys:
                    finalized_keys.append(current_top_key)
                    seen_keys.add(current_top_key)
                current_top_key = None
                top_key_has_colon = False
                top_key_has_value = False
            if stack and stack[-1] == "{":
                stack.pop()
        elif ch == "]":
            if stack and stack[-1] == "[":
                stack.pop()
        elif ch == ":" and len(stack) == 1 and stack[0] == "{" and current_top_key is not None and not top_key_has_colon:
            top_key_has_colon = True
        elif ch == "," and len(stack) == 1 and stack[0] == "{":
            if current_top_key is not None and top_key_has_value:
                if current_top_key not in seen_keys:
                    finalized_keys.append(current_top_key)
                    seen_keys.add(current_top_key)
            current_top_key = None
            top_key_has_colon = False
            top_key_has_value = False
            expecting_key = True
        else:
            if len(stack) == 1 and stack[0] == "{" and top_key_has_colon:
                top_key_has_value = True
        i += 1

    speculative_keys: List[str] = []
    if current_top_key is not None and current_top_key not in seen_keys:
        if top_key_has_value or top_key_has_colon:
            speculative_keys.append(current_top_key)

    return {
        "stack": stack,
        "in_string": in_string,
        "escape_next": escape_next,
        "string_start": string_start,
        "expecting_key": expecting_key,
        "current_top_key": current_top_key,
        "top_key_has_colon": top_key_has_colon,
        "top_key_has_value": top_key_has_value,
        "finalized_keys": finalized_keys,
        "speculative_keys": speculative_keys,
    }


def _complete_partial_token(work: str, repairs: List[str]) -> str:
    """Repair dangling literal prefixes, incomplete numbers, or trailing commas outside strings."""
    stripped = work.rstrip()
    if not stripped:
        return "{}"

    # Check trailing partial keyword literals: true / false / null
    for kw in ("true", "false", "null"):
        for prefix_len in range(len(kw) - 1, 0, -1):
            pref = kw[:prefix_len]
            if stripped.endswith(pref):
                before_idx = len(stripped) - prefix_len
                if before_idx == 0 or stripped[before_idx - 1] in (":", ",", "[", " ", "\t", "\n"):
                    repairs.append(f"complete_literal_{kw}")
                    return stripped + kw[prefix_len:]

    # Trailing incomplete exponent or decimal point in number
    if stripped.endswith(("e", "E", "e+", "E+", "e-", "E-")):
        repairs.append("complete_number_exponent")
        return stripped + "0"
    if stripped.endswith("."):
        repairs.append("complete_number_decimal")
        return stripped + "0"
    if stripped.endswith("-") and len(stripped) >= 2 and stripped[-2] in (":", ",", "[", " "):
        repairs.append("complete_negative_stub")
        return stripped + "0"

    return stripped


def _trim_dangling_object_entry(work: str, state: Dict[str, Any], dangling_value_policy: str, repairs: List[str]) -> Tuple[str, bool]:
    """Handle incomplete key or 'key:' at the tail of an object."""
    if not state["stack"] or state["stack"][-1] != "{":
        return work, False

    s = work.rstrip()
    if state["in_string"] and state["expecting_key"]:
        # Unclosed object key name, e.g. '{"a": 1, "li' -> drop back to comma or '{'
        cut = state["string_start"]
        prefix = work[:cut].rstrip()
        if prefix.endswith(","):
            prefix = prefix[:-1].rstrip()
        repairs.append("drop_incomplete_key")
        return prefix, True

    if state["current_top_key"] is not None and not state["top_key_has_colon"]:
        # Complete key string without colon yet: '{"a": 1, "limit"'
        last_quote_pair = work.rfind('"', 0, len(work))
        if last_quote_pair != -1:
            # Find opening quote of that key
            idx = last_quote_pair - 1
            while idx >= 0:
                if work[idx] == '"' and (idx == 0 or work[idx - 1] != "\\"):
                    break
                idx -= 1
            prefix = work[:idx].rstrip()
            if prefix.endswith(","):
                prefix = prefix[:-1].rstrip()
            repairs.append("drop_key_without_colon")
            return prefix, True

    if state["current_top_key"] is not None and state["top_key_has_colon"] and not state["top_key_has_value"]:
        if dangling_value_policy == "null":
            repairs.append("fill_dangling_value_null")
            return s + " null", False
        # Drop key + colon
        colon_idx = s.rfind(":")
        if colon_idx != -1:
            before_colon = s[:colon_idx].rstrip()
            if before_colon.endswith('"'):
                q_idx = before_colon.rfind('"', 0, len(before_colon) - 1)
                while q_idx > 0 and before_colon[q_idx - 1] == "\\":
                    q_idx = before_colon.rfind('"', 0, q_idx - 1)
                prefix = before_colon[:q_idx].rstrip()
                if prefix.endswith(","):
                    prefix = prefix[:-1].rstrip()
                repairs.append("drop_dangling_colon_entry")
                return prefix, True

    return work, False


def heal_partial_json(raw_buffer: str, dangling_value_policy: str = "null") -> HealParseResult:
    """Heals a partial JSON object/array string and parses it with finalized/speculative keys."""
    if not raw_buffer or not raw_buffer.strip():
        return HealParseResult(
            raw_buffer=raw_buffer,
            healed_json="{}",
            parsed={},
            is_complete=False,
            healed=True,
            repairs_applied=["empty_to_object"],
        )

    # Fast path: already valid and complete JSON
    stripped = raw_buffer.strip()
    try:
        parsed_fast = json.loads(stripped)
        state_fast = _scan_json_state(stripped)
        if not state_fast["stack"] and not state_fast["in_string"]:
            fin = list(parsed_fast.keys()) if isinstance(parsed_fast, dict) else []
            return HealParseResult(
                raw_buffer=raw_buffer,
                healed_json=stripped,
                parsed=parsed_fast,
                is_complete=True,
                healed=False,
                finalized_keys=fin,
                speculative_keys=[],
            )
    except Exception:
        pass

    repairs: List[str] = []
    work = raw_buffer.lstrip()
    state = _scan_json_state(work)
    orig_finalized = list(state["finalized_keys"])
    orig_speculative = list(state["speculative_keys"])

    # 1. Handle incomplete object key or key without value
    work, dropped_key = _trim_dangling_object_entry(work, state, dangling_value_policy, repairs)
    if dropped_key:
        state = _scan_json_state(work)

    # 2. Close unclosed string safely (fixing trailing odd backslash or incomplete \uXXXX)
    if state["in_string"]:
        if state["escape_next"]:
            work = work[:-1]
            repairs.append("strip_trailing_escape")
        else:
            # Check trailing incomplete \uXXXX
            tail_u = work.rfind("\\u")
            if tail_u != -1 and len(work) - tail_u < 6 and "\\\\" not in work[tail_u:]:
                work = work[:tail_u]
                repairs.append("strip_incomplete_unicode_escape")
        work += '"'
        repairs.append("close_unclosed_string")
    else:
        # 3. Complete partial literal / number stub
        work = _complete_partial_token(work, repairs)

    # 4. Strip trailing comma before closing containers
    work_r = work.rstrip()
    if work_r.endswith(","):
        work = work_r[:-1]
        repairs.append("strip_trailing_comma")

    # 5. Re-scan and close any remaining open '[' or '{'
    final_state = _scan_json_state(work)
    if final_state["stack"]:
        closing = "".join("}" if c == "{" else "]" for c in reversed(final_state["stack"]))
        work = work + closing
        repairs.append(f"close_containers:{closing}")

    try:
        parsed = json.loads(work)
        # Reconcile finalized vs speculative keys against parsed dict
        finalized = [k for k in orig_finalized if not isinstance(parsed, dict) or k in parsed]
        speculative = [
            k for k in orig_speculative
            if (not isinstance(parsed, dict) or k in parsed) and k not in finalized
        ]
        if isinstance(parsed, dict):
            for k in parsed.keys():
                if k not in finalized and k not in speculative:
                    speculative.append(k)
        return HealParseResult(
            raw_buffer=raw_buffer,
            healed_json=work,
            parsed=parsed,
            is_complete=False,
            healed=True,
            repairs_applied=repairs,
            finalized_keys=finalized,
            speculative_keys=speculative,
        )
    except Exception as exc:
        return HealParseResult(
            raw_buffer=raw_buffer,
            healed_json=work,
            parsed=None,
            is_complete=False,
            healed=True,
            repairs_applied=repairs,
            finalized_keys=state["finalized_keys"],
            speculative_keys=state["speculative_keys"],
            error=str(exc),
        )


class StreamingToolCallHealer:
    """Stateful incremental parser for streaming LLM tool-call argument deltas."""

    def __init__(self, dangling_value_policy: str = "null") -> None:
        if dangling_value_policy not in ("null", "drop"):
            raise ValueError("dangling_value_policy must be 'null' or 'drop'")
        self.dangling_value_policy = dangling_value_policy
        self._chunks: List[str] = []

    @property
    def buffer(self) -> str:
        return "".join(self._chunks)

    def feed(self, chunk: str) -> HealParseResult:
        if chunk:
            self._chunks.append(chunk)
        return heal_partial_json(self.buffer, dangling_value_policy=self.dangling_value_policy)

    def reset(self) -> None:
        self._chunks.clear()


class ToolCallStreamRouter:
    """Multiplexes concurrent partial JSON argument streams keyed by call_id or index."""

    def __init__(self, dangling_value_policy: str = "null") -> None:
        self.dangling_value_policy = dangling_value_policy
        self._streams: Dict[str, StreamingToolCallHealer] = {}

    def feed(self, call_id: str, chunk: str) -> HealParseResult:
        if call_id not in self._streams:
            self._streams[call_id] = StreamingToolCallHealer(self.dangling_value_policy)
        return self._streams[call_id].feed(chunk)

    def get(self, call_id: str) -> Optional[HealParseResult]:
        if call_id not in self._streams:
            return None
        return heal_partial_json(self._streams[call_id].buffer, self.dangling_value_policy)
