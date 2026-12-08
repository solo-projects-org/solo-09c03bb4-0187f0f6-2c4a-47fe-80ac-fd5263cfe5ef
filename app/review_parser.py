# -*- coding: utf-8 -*-
"""Incremental, byte-chunk-independent parser for the review verdict array.

The re-judgment (复判) process writes a UTF-8 JSON result array that is consumed
by ``POST /v1/review/sessions/{id}/results`` (bare array) or
``POST /v1/review/reconcile`` (envelope
``{"workpiece_ids": [...], "results": [...]}``)::

    [
      {"seq": 0, "workpiece_id": "WP-001", "verdict": 1,
       "conf": [0.91, 0.88, ...]},
      ...
    ]

Hard requirements this module guarantees:

* **Any byte split gives the same conclusion.** The parser is a true
  incremental state machine: arbitrary ``feed_bytes`` chunk boundaries are
  absorbed, including a split in the middle of a multibyte UTF-8 character
  (an incremental UTF-8 decoder buffers the partial sequence). The HTTP layer
  additionally reassembles the body into a spool file before parsing, so
  transport chunking cannot influence the result.
* **A truncated tail never loses earlier complete verdicts.** An item is
  recorded only when its closing ``}`` has been consumed. EOF mid-object /
  mid-array sets ``truncated=True`` with a reason; every fully closed item
  stays in ``ParseReport.items``.
* **Confidence arrays larger than 64 KiB stay verifiable with O(1) auxiliary
  memory per array.** The ``conf`` number elements are scanned one token at a
  time; :class:`ConfStats` keeps count / Kahan sum / min / max / range
  violations / a rolling BLAKE2b digest. The array is never turned into a
  Python list of floats, so parse memory does not grow with array length.
* **Malformed input is contained.** A syntax error stops further structural
  parsing but retains all items already closed; the error is reported with a
  decoded-character offset instead of raising.

The parser is pure standard library and has no FastAPI dependency, so it is
directly unit-testable (including a sweep over every split position).
"""
from __future__ import annotations

import codecs
import hashlib
import math
import re
from dataclasses import dataclass, field
from typing import Optional

# ---------------------------------------------------------------------------
# Grammar helpers
# ---------------------------------------------------------------------------

_WHITESPACE = frozenset(" \t\r\n")
_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")
_NUMBER_CHARS = frozenset("0123456789+-eE.")
_NUMBER_RE = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?")
_INT_RE = re.compile(r"-?(?:0|[1-9][0-9]*)")

# Item-level field error codes (stable strings used by the reconciliation
# engine; Chinese human messages live in app/review_engine.py).
ERR_SEQ_MISSING = "SEQ_MISSING"
ERR_SEQ_NOT_INTEGER = "SEQ_NOT_INTEGER"
ERR_WPID_MISSING = "WORKPIECE_ID_MISSING"
ERR_VERDICT_MISSING = "VERDICT_MISSING"
ERR_VERDICT_BAD = "VERDICT_BAD_VALUE"
ERR_CONF_BAD_NUMBER = "CONF_BAD_NUMBER"
ERR_CONF_NOT_ARRAY = "CONF_NOT_ARRAY"


@dataclass
class ConfStats:
    """Streaming summary of one item's ``conf`` number array.

    All state is O(1) in the number of confidence values: no element is
    retained. ``digest`` is an 8-byte BLAKE2b of the original number tokens
    (each followed by a unit separator) so two identical arrays produce the
    same checksum regardless of whitespace.
    """

    count: int = 0
    _sum: float = 0.0
    _kahan_c: float = 0.0
    min: Optional[float] = None
    max: Optional[float] = None
    range_violations: int = 0
    invalid_tokens: int = 0
    _digest: "hashlib._Hash" = field(
        default_factory=lambda: hashlib.blake2b(digest_size=8)
    )

    def observe_token(self, token: str) -> bool:
        """Validate and accumulate one raw JSON number token.

        Returns ``True`` when the token is a finite JSON number.
        """
        if _NUMBER_RE.fullmatch(token) is None:
            self.invalid_tokens += 1
            return False
        value = float(token)
        if not math.isfinite(value):  # e.g. 1e999 parses to inf
            self.invalid_tokens += 1
            return False
        self.count += 1
        # Kahan compensated summation (O(1), better mean stability).
        y = value - self._kahan_c
        t = self._sum + y
        self._kahan_c = (t - self._sum) - y
        self._sum = t
        if self.min is None or value < self.min:
            self.min = value
        if self.max is None or value > self.max:
            self.max = value
        if value < 0.0 or value > 1.0:
            self.range_violations += 1
        self._digest.update(token.encode("ascii", errors="replace"))
        self._digest.update(b"\x1f")
        return True

    @property
    def digest(self) -> str:
        """Hex digest of all scanned number tokens (O(1) state)."""
        return self._digest.hexdigest()

    def merge(self, other: "ConfStats") -> None:
        """Merge another O(1) summary (used for duplicate windows)."""
        if other.count == 0:
            return
        self.count += other.count
        # Merge Kahan sums approximately by adding the corrected totals.
        self._sum += other._sum
        self._kahan_c += other._kahan_c
        self.min = other.min if self.min is None else (
            self.min if self.min < other.min else other.min
        )
        self.max = other.max if self.max is None else (
            self.max if self.max > other.max else other.max
        )
        self.range_violations += other.range_violations
        self.invalid_tokens += other.invalid_tokens
        self._digest.update(other._digest.hexdigest().encode("ascii"))

    def to_dict(self) -> dict:
        mean = (self._sum / self.count) if self.count else None
        return {
            "count": self.count,
            "mean": round(mean, 12) if mean is not None else None,
            "min": self.min,
            "max": self.max,
            "range_violations": self.range_violations,
            "invalid_tokens": self.invalid_tokens,
            "digest": self._digest.hexdigest(),
        }


@dataclass
class ItemRecord:
    """One fully closed result item, with whatever fields were extractable."""

    ordinal: int  # 0-based position of this object among array elements
    seq: Optional[int] = None
    workpiece_id: Optional[str] = None
    verdict: Optional[int] = None
    conf: Optional[ConfStats] = None
    seen_seq: bool = False
    seen_wpid: bool = False
    seen_verdict: bool = False
    seen_conf: bool = False
    errors: list[str] = field(default_factory=list)


@dataclass
class ParseReport:
    items: list[ItemRecord]
    mode: str
    manifest: Optional[list[str]] = None
    manifest_complete: bool = False
    truncated: bool = False
    complete: bool = False
    error: Optional[str] = None
    error_char_offset: Optional[int] = None
    truncation_reason: Optional[str] = None
    bytes_total: int = 0
    char_total: int = 0
    warnings: list[str] = field(default_factory=list)

    @property
    def conf_values_scanned(self) -> int:
        return sum(it.conf.count for it in self.items if it.conf is not None)


# ---------------------------------------------------------------------------
# Streaming parser
# ---------------------------------------------------------------------------

# State names.
S_START = "start"
S_ARRAY_OPEN = "array_open"
S_ARRAY_COMMA = "array_comma"
S_ARRAY_AFTER_ITEM = "array_after_item"
S_TOP_CLOSED = "top_closed"
S_OBJ_KEY = "obj_key"
S_OBJ_AFTER_KEY = "obj_after_key"
S_OBJ_EXPECT_VALUE = "obj_expect_value"
S_OBJ_AFTER_VALUE = "obj_after_value"
S_STRING = "string"
S_NUMBER = "number"
S_LITERAL = "literal"
S_CONF_BODY = "conf_body"
S_CONF_NUMBER = "conf_number"
S_CONF_AFTER_NUM = "conf_after_num"
S_SKIP = "skip"
S_ENV_OPEN = "env_open"
S_ENV_AFTER_KEY = "env_after_key"
S_ENV_EXPECT_VALUE = "env_expect_value"
S_ENV_AFTER_VALUE = "env_after_value"
S_MANIFEST_OPEN = "manifest_open"
S_MANIFEST_AFTER_STR = "manifest_after_str"
S_DONE = "done"


class StreamingReviewParser:
    """Feed arbitrary byte chunks; read :meth:`finish` for the report."""

    def __init__(self, mode: str = "array"):
        if mode not in ("array", "envelope"):
            raise ValueError(f"unknown parser mode: {mode!r}")
        self.mode = mode
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="strict")

        self.state = S_START
        self.bytes_total = 0
        self.char_count = 0

        self.items: list[ItemRecord] = []
        self.ordinal = 0
        self.cur: Optional[ItemRecord] = None

        # Current object key + string scanning.
        self.key: Optional[str] = None
        self.str_mode: Optional[str] = None  # key|wpid|manifest|skip
        self.str_buf: Optional[list[str]] = None
        self.str_esc = False
        self.str_u: Optional[list[str]] = None
        self.str_high: Optional[str] = None
        self.str_return_state: Optional[str] = None
        self.post_value_state: str = S_OBJ_AFTER_VALUE

        # Number / literal token scanning.
        self.num_buf: list[str] = []
        self.num_target: str = "skip"  # seq|verdict|skip|conf
        self.lit_buf = ""
        self.lit_target = "skip"

        # Generic nested-value skipping.
        self.skip_depth = 0
        self.skip_str = False
        self.skip_esc = False
        self.skip_u: Optional[list[str]] = None

        # Envelope manifest extraction.
        self.manifest: list[str] = []
        self.manifest_complete = False
        self.results_seen = False
        self.results_is_top = mode == "array"

        self.fatal_error: Optional[str] = None
        self.fatal_offset: Optional[int] = None
        self.warnings: list[str] = []
        self._bom_handled = False

    # -- public API ---------------------------------------------------------

    def feed_bytes(self, data: bytes) -> None:
        self.bytes_total += len(data)
        if self.fatal_error is not None:
            # Keep byte accounting exact even after a fatal syntax error.
            try:
                self._decoder.decode(data)
            except UnicodeDecodeError:
                pass
            return
        try:
            text = self._decoder.decode(data)
        except UnicodeDecodeError as exc:
            self._fatal(f"请求体不是合法 UTF-8: {exc}")
            return
        self._feed_text(text)

    def finish(self) -> ParseReport:
        try:
            tail = self._decoder.decode(b"", final=True)
            if tail:
                self._feed_text(tail)
        except UnicodeDecodeError as exc:
            # A cut in the middle of a multibyte sequence at EOF is the
            # expected signature of a truncated tail.
            if self.fatal_error is None:
                self.truncated_utf8 = str(exc)

        complete = False
        truncated = False
        reason: Optional[str] = None
        if self.fatal_error is None:
            if self.state in (S_TOP_CLOSED, S_DONE):
                complete = True
            else:
                truncated = True
                reason = self._truncation_reason()

        manifest = self.manifest if self.mode == "envelope" else None
        return ParseReport(
            items=self.items,
            mode=self.mode,
            manifest=manifest,
            manifest_complete=self.manifest_complete,
            truncated=truncated,
            complete=complete,
            error=self.fatal_error,
            error_char_offset=self.fatal_offset,
            truncation_reason=reason,
            bytes_total=self.bytes_total,
            char_total=self.char_count,
            warnings=list(self.warnings),
        )

    # -- feeding ------------------------------------------------------------

    def _feed_text(self, text: str) -> None:
        if not self._bom_handled:
            if not text:
                return  # decoder buffered an incomplete leading sequence (e.g. split BOM)
            self._bom_handled = True
            # RFC 8259 allows implementations to ignore a leading UTF-8 BOM.
            if text.startswith("\ufeff"):
                text = text[1:]
        for ch in text:
            self.char_count += 1
            self._char(ch)
            if self.fatal_error is not None:
                return

    def _fatal(self, message: str) -> None:
        if self.fatal_error is None:
            self.fatal_error = message
            self.fatal_offset = self.char_count

    def _truncation_reason(self) -> str:
        s = self.state
        mapping = {
            S_START: "报文为空，或缺少顶层 JSON 数组起始 '['",
            S_ARRAY_OPEN: "结果数组刚开头即被截断（缺少元素或 ']'）",
            S_ARRAY_COMMA: "结果数组在逗号之后、下一元素之前被截断",
            S_ARRAY_AFTER_ITEM: "最后一个裁窗对象已闭合，但数组缺少 ',' 或 ']'（断尾）",
            S_OBJ_KEY: "裁窗对象在键位置被截断（对象未闭合）",
            S_STRING: "字符串（键或工件号/置信度外的文本）在闭合引号之前被截断",
            S_OBJ_AFTER_KEY: "裁窗对象键之后缺少 ':'",
            S_OBJ_EXPECT_VALUE: "裁窗字段值刚开始即被截断",
            S_OBJ_AFTER_VALUE: "裁窗字段之后、',' 或 '}' 之前被截断（对象未闭合）",
            S_NUMBER: "数字 token 在中途被截断",
            S_LITERAL: "true/false/null 字面量在中途被截断",
            S_CONF_BODY: "像素置信度数组在元素位置被截断",
            S_CONF_NUMBER: "像素置信度数字在中途被截断",
            S_CONF_AFTER_NUM: "像素置信度数字之后、',' 或 ']' 之前被截断",
            S_SKIP: "未知嵌套值（对象/数组）未闭合即被截断",
            S_ENV_OPEN: "外层信封对象在键位置被截断",
            S_ENV_AFTER_KEY: "信封键之后缺少 ':'",
            S_ENV_EXPECT_VALUE: "信封字段值刚开始即被截断",
            S_ENV_AFTER_VALUE: "信封字段之后、',' 或 '}' 之前被截断",
            S_MANIFEST_OPEN: "workpiece_ids 清单数组在元素位置被截断",
            S_MANIFEST_AFTER_STR: "workpiece_ids 字符串之后、',' 或 ']' 之前被截断",
        }
        return mapping.get(s, f"报文在状态 {s} 处被截断")

    # -- main state dispatch ------------------------------------------------

    def _char(self, c: str) -> None:
        s = self.state

        if s == S_START:
            if c in _WHITESPACE:
                return
            if self.mode == "array":
                if c == "[":
                    self.state = S_ARRAY_OPEN
                else:
                    self._fatal(f"结果报文必须是 JSON 数组，首个非空白字符应为 '['，实际为 {c!r}")
            else:
                if c == "{":
                    self.state = S_ENV_OPEN
                else:
                    self._fatal(f"reconcile 报文必须是 JSON 对象 {{...}}，首个非空白字符应为 '{{'，实际为 {c!r}")
            return

        if s == S_TOP_CLOSED:
            if c in _WHITESPACE:
                return
            self._fatal(f"顶层数组结束后存在多余内容: {c!r}")
            return

        # ---- result array (shared by bare-array and envelope.results) ----
        if s == S_ARRAY_OPEN:
            if c in _WHITESPACE:
                return
            if c == "{":
                self._begin_item()
                self.state = S_OBJ_KEY
            elif c == "]":
                self._close_results_array()
            else:
                self._fatal(f"结果数组内应为裁窗对象 '{{' 或结束 ']'，遇到 {c!r}")
            return

        if s == S_ARRAY_COMMA:
            if c in _WHITESPACE:
                return
            if c == "{":
                self._begin_item()
                self.state = S_OBJ_KEY
            elif c == "]":
                self.warnings.append("结果数组存在尾随逗号，已按完整数组处理")
                self._close_results_array()
            else:
                self._fatal(f"逗号后应为裁窗对象 '{{' 或 ']'，遇到 {c!r}")
            return

        if s == S_ARRAY_AFTER_ITEM:
            if c in _WHITESPACE:
                return
            if c == ",":
                self.state = S_ARRAY_COMMA
            elif c == "]":
                self._close_results_array()
            else:
                self._fatal(f"裁窗对象 '}}' 之后应为 ',' 或 ']'，遇到 {c!r}")
            return

        # ---- item object ----
        if s == S_OBJ_KEY:
            if c in _WHITESPACE:
                return
            if c == "}":
                self._close_item()
                self.state = S_ARRAY_AFTER_ITEM
            elif c == '"':
                self._start_string(mode="key", buf=[], return_state=S_OBJ_AFTER_KEY)
            else:
                self._fatal(f"裁窗对象的键必须是双引号字符串，遇到 {c!r}")
            return

        if s == S_OBJ_AFTER_KEY:
            if c in _WHITESPACE:
                return
            if c == ":":
                self.state = S_OBJ_EXPECT_VALUE
            else:
                self._fatal(f"对象键 {self.key!r} 之后应为 ':'，遇到 {c!r}")
            return

        if s == S_OBJ_EXPECT_VALUE:
            if c in _WHITESPACE:
                return
            self._dispatch_item_value(c)
            return

        if s == S_OBJ_AFTER_VALUE:
            if c in _WHITESPACE:
                return
            if c == ",":
                self.state = S_OBJ_KEY
            elif c == "}":
                self._close_item()
                self.state = S_ARRAY_AFTER_ITEM
            else:
                self._fatal(f"字段 {self.key!r} 的值之后应为 ',' 或 '}}'，遇到 {c!r}")
            return

        # ---- generic string scanning ----
        if s == S_STRING:
            self._char_string(c)
            return

        # ---- number token ----
        if s == S_NUMBER:
            if c in _NUMBER_CHARS:
                self.num_buf.append(c)
                return
            token = "".join(self.num_buf)
            self._finish_number_token(token)
            self.state = self.post_value_state
            self._char(c)  # re-dispatch the delimiter in the post-value state
            return

        # ---- literal true/false/null ----
        if s == S_LITERAL:
            if c.isalpha():
                self.lit_buf.append(c)
                return
            self._finish_literal()
            self.state = self.post_value_state
            self._char(c)
            return

        # ---- confidence array ----
        if s == S_CONF_BODY:
            if c in _WHITESPACE:
                return
            if c == "]":
                if self.cur is not None:
                    self.cur.seen_conf = True
                self.state = S_OBJ_AFTER_VALUE
                return
            if c == "-" or c.isdigit():
                self.num_buf = [c]
                self.num_target = "conf"
                self.state = S_CONF_NUMBER
                return
            self._fatal(f"像素置信度数组元素必须是数字，遇到 {c!r}")
            return

        if s == S_CONF_NUMBER:
            if c in _NUMBER_CHARS:
                self.num_buf.append(c)
                return
            token = "".join(self.num_buf)
            if self.cur is not None and self.cur.conf is not None:
                if not self.cur.conf.observe_token(token):
                    self.cur.errors.append(f"{ERR_CONF_BAD_NUMBER}:{token[:32]}")
            self.state = S_CONF_AFTER_NUM
            self._char(c)
            return

        if s == S_CONF_AFTER_NUM:
            if c in _WHITESPACE:
                return
            if c == ",":
                self.state = S_CONF_BODY
            elif c == "]":
                if self.cur is not None:
                    self.cur.seen_conf = True
                self.state = S_OBJ_AFTER_VALUE
            else:
                self._fatal(f"置信度数字之后应为 ',' 或 ']'，遇到 {c!r}")
            return

        # ---- generic skipped nested value ----
        if s == S_SKIP:
            self._char_skip(c)
            return

        # ---- envelope object ----
        if s == S_ENV_OPEN:
            if c in _WHITESPACE:
                return
            if c == "}":
                self.state = S_DONE
            elif c == '"':
                self._start_string(mode="key", buf=[], return_state=S_ENV_AFTER_KEY)
            else:
                self._fatal(f"reconcile 信封对象的键必须是字符串，遇到 {c!r}")
            return

        if s == S_ENV_AFTER_KEY:
            if c in _WHITESPACE:
                return
            if c == ":":
                self.state = S_ENV_EXPECT_VALUE
            else:
                self._fatal(f"信封键 {self.key!r} 之后应为 ':'，遇到 {c!r}")
            return

        if s == S_ENV_EXPECT_VALUE:
            if c in _WHITESPACE:
                return
            if self.key in ("workpiece_ids", "manifest") and c == "[":
                self.manifest = []
                self.manifest_complete = False
                self.state = S_MANIFEST_OPEN
                return
            if self.key == "results" and c == "[":
                self.results_seen = True
                self.results_is_top = False
                self.state = S_ARRAY_OPEN
                return
            if self.key == "results":
                self.warnings.append("信封中的 results 字段不是 JSON 数组，按空结果处理")
            self._dispatch_value(c, after_state=S_ENV_AFTER_VALUE, key=self.key)
            return

        if s == S_ENV_AFTER_VALUE:
            if c in _WHITESPACE:
                return
            if c == ",":
                self.state = S_ENV_OPEN
            elif c == "}":
                self.state = S_DONE
            else:
                self._fatal(f"信封字段 {self.key!r} 之后应为 ',' 或 '}}'，遇到 {c!r}")
            return

        # ---- manifest string array ----
        if s == S_MANIFEST_OPEN:
            if c in _WHITESPACE:
                return
            if c == "]":
                self.manifest_complete = True
                self.state = S_ENV_AFTER_VALUE
            elif c == '"':
                self._start_string(mode="manifest", buf=[], return_state=None)
            else:
                self._fatal("workpiece_ids/manifest 必须是字符串数组")
            return

        if s == S_MANIFEST_AFTER_STR:
            if c in _WHITESPACE:
                return
            if c == ",":
                self.state = S_MANIFEST_OPEN
            elif c == "]":
                self.manifest_complete = True
                self.state = S_ENV_AFTER_VALUE
            else:
                self._fatal("清单字符串之后应为 ',' 或 ']'")
            return

        # S_DONE: nothing more expected (whitespace handled by feed finish).
        if s == S_DONE:
            if c in _WHITESPACE:
                return
            self._fatal(f"信封结束后存在多余内容: {c!r}")
            return

        self._fatal(f"解析器进入未处理状态 {s!r}")

    # -- helpers ------------------------------------------------------------

    def _begin_item(self) -> None:
        self.cur = ItemRecord(ordinal=self.ordinal)
        self.ordinal += 1
        self.key = None

    def _close_results_array(self) -> None:
        if self.results_is_top:
            self.state = S_TOP_CLOSED
        else:
            self.state = S_ENV_AFTER_VALUE

    def _close_item(self) -> None:
        if self.cur is None:
            return
        if not self.cur.seen_seq:
            self.cur.errors.append(ERR_SEQ_MISSING)
        if not self.cur.seen_wpid:
            self.cur.errors.append(ERR_WPID_MISSING)
        if not self.cur.seen_verdict:
            self.cur.errors.append(ERR_VERDICT_MISSING)
        self.items.append(self.cur)
        self.cur = None

    def _start_string(self, mode: str, buf: Optional[list[str]],
                      return_state: Optional[str]) -> None:
        self.str_mode = mode
        self.str_buf = buf
        self.str_esc = False
        self.str_u = None
        self.str_high = None
        self.str_return_state = return_state
        self.state = S_STRING

    def _char_string(self, c: str) -> None:
        if self.str_u is not None:
            if c in _HEX_DIGITS:
                self.str_u.append(c)
                if len(self.str_u) == 4:
                    codepoint = int("".join(self.str_u), 16)
                    self.str_u = None
                    self._append_codepoint(codepoint)
            else:
                self._fatal(f"\\u 转义后必须是 4 位十六进制，遇到 {c!r}")
            return

        if self.str_esc:
            self.str_esc = False
            if c == "u":
                self.str_u = []
                return
            mapped = {
                '"': '"', "\\": "\\", "/": "/",
                "b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t",
            }.get(c)
            if mapped is None:
                self._fatal(f"非法 JSON 字符串转义 \\{c}")
                return
            if self.str_buf is not None:
                self.str_buf.append(mapped)
            return

        if c == "\\":
            self.str_esc = True
            return
        if c == '"':
            value = "".join(self.str_buf) if self.str_buf is not None else None
            self._close_string(value)
            return
        if self.str_buf is not None:
            self.str_buf.append(c)

    def _append_codepoint(self, codepoint: int) -> None:
        # Handle UTF-16 surrogate pairs in \uXXXX escapes.
        if 0xD800 <= codepoint <= 0xDBFF:
            self.str_high = chr(codepoint)
            return
        if 0xDC00 <= codepoint <= 0xDFFF and self.str_high is not None:
            high = ord(self.str_high) - 0xD800
            low = codepoint - 0xDC00
            ch = chr(0x10000 + (high << 10) + low)
            self.str_high = None
        else:
            ch = chr(codepoint)
            self.str_high = None
        if self.str_buf is not None:
            self.str_buf.append(ch)

    def _close_string(self, value: Optional[str]) -> None:
        mode = self.str_mode
        self.str_mode = None
        self.str_buf = None
        self.str_esc = False
        self.str_u = None
        self.str_high = None
        if mode == "key":
            self.key = value
            self.state = self.str_return_state or S_OBJ_AFTER_KEY
        elif mode == "wpid":
            if self.cur is not None:
                self.cur.workpiece_id = value
                self.cur.seen_wpid = True
            self.state = self.post_value_state
        elif mode == "manifest":
            if value is not None:
                self.manifest.append(value)
            self.state = S_MANIFEST_AFTER_STR
        elif mode == "skip":
            self.state = self.post_value_state
        else:
            self._fatal(f"内部错误：未知字符串模式 {mode!r}")

    def _dispatch_item_value(self, c: str) -> None:
        self.post_value_state = S_OBJ_AFTER_VALUE
        key = self.key
        if c == '"':
            if key == "workpiece_id" and self.cur is not None:
                self._start_string(mode="wpid", buf=[], return_state=None)
            else:
                self._start_string(mode="skip", buf=None, return_state=None)
            return
        if c == "[":
            if key == "conf" and self.cur is not None:
                self.cur.seen_conf = True
                if self.cur.conf is None:
                    self.cur.conf = ConfStats()
                self.state = S_CONF_BODY
            else:
                self._begin_skip_container()
            return
        if c == "{":
            self._begin_skip_container()
            return
        if c == "-" or c.isdigit():
            target = "skip"
            if key == "seq":
                target = "seq"
            elif key == "verdict":
                target = "verdict"
            self.num_buf = [c]
            self.num_target = target
            self.state = S_NUMBER
            return
        if c in "tfn":
            self.lit_buf = c
            self.lit_target = "verdict" if key == "verdict" else (
                "seq" if key == "seq" else "skip"
            )
            self.state = S_LITERAL
            return
        self._fatal(f"字段 {key!r} 的值起始字符非法: {c!r}")

    def _dispatch_value(self, c: str, after_state: str, key: Optional[str]) -> None:
        """Dispatch any value in the envelope object context."""
        self.post_value_state = after_state
        if c == '"':
            self._start_string(mode="skip", buf=None, return_state=None)
        elif c in "[{":
            self._begin_skip_container()
        elif c == "-" or c.isdigit():
            self.num_buf = [c]
            self.num_target = "skip"
            self.state = S_NUMBER
        elif c in "tfn":
            self.lit_buf = c
            self.lit_target = "skip"
            self.state = S_LITERAL
        else:
            self._fatal(f"字段 {key!r} 的值起始字符非法: {c!r}")

    def _begin_skip_container(self) -> None:
        self.skip_depth = 1
        self.skip_str = False
        self.skip_esc = False
        self.skip_u = None
        self.state = S_SKIP

    def _char_skip(self, c: str) -> None:
        if self.skip_u is not None:
            if c in _HEX_DIGITS:
                self.skip_u.append(c)
                if len(self.skip_u) == 4:
                    self.skip_u = None
            else:
                self._fatal("跳过嵌套值时 \\u 转义非法")
            return
        if self.skip_str:
            if self.skip_esc:
                self.skip_esc = False
                if c == "u":
                    self.skip_u = []
            elif c == "\\":
                self.skip_esc = True
            elif c == '"':
                self.skip_str = False
            return
        if c in _WHITESPACE:
            return
        if c == '"':
            self.skip_str = True
        elif c in "[{":
            self.skip_depth += 1
        elif c in "]}":
            self.skip_depth -= 1
            if self.skip_depth == 0:
                self.state = self.post_value_state

    def _finish_number_token(self, token: str) -> None:
        if _NUMBER_RE.fullmatch(token) is None:
            if self.cur is not None and self.num_target in ("seq", "verdict"):
                self.cur.errors.append(
                    f"{ERR_SEQ_NOT_INTEGER if self.num_target == 'seq' else ERR_VERDICT_BAD}:{token[:32]}"
                )
            return
        if self.num_target == "seq" and self.cur is not None:
            if _INT_RE.fullmatch(token) is not None:
                self.cur.seq = int(token)
                self.cur.seen_seq = True
            else:
                self.cur.errors.append(f"{ERR_SEQ_NOT_INTEGER}:{token[:32]}")
        elif self.num_target == "verdict" and self.cur is not None:
            if token in ("0", "1"):
                self.cur.verdict = int(token)
                self.cur.seen_verdict = True
            else:
                self.cur.errors.append(f"{ERR_VERDICT_BAD}:{token[:32]}")

    def _finish_literal(self) -> None:
        literal = self.lit_buf
        if self.lit_target in ("seq", "verdict") and self.cur is not None:
            code = ERR_SEQ_NOT_INTEGER if self.lit_target == "seq" else ERR_VERDICT_BAD
            self.cur.errors.append(f"{code}:{literal[:16]}")


# ---------------------------------------------------------------------------
# Convenience drivers
# ---------------------------------------------------------------------------

def parse_result_array_bytes(data: bytes, mode: str = "array") -> ParseReport:
    """Parse a complete in-memory byte string (used by unit tests)."""
    parser = StreamingReviewParser(mode=mode)
    parser.feed_bytes(data)
    return parser.finish()


def parse_result_array_file(path: str, block_size: int = 64 * 1024,
                            mode: str = "array") -> ParseReport:
    """Stream-parse a spooled body file in fixed-size blocks.

    The read buffer is ``block_size`` bytes; neither the file nor the decoded
    text is ever fully materialized. Confidence arrays inside are scanned with
    O(1) per-array state.
    """
    parser = StreamingReviewParser(mode=mode)
    with open(path, "rb") as handle:
        while True:
            block = handle.read(block_size)
            if not block:
                break
            parser.feed_bytes(block)
    return parser.finish()
