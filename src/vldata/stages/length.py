"""Length-based filters — crude but eliminate a lot of obviously-broken rows."""
from __future__ import annotations

from typing import Iterable, Iterator

from ..schema import Record
from .base import Stage


class LengthFilter(Stage):
    name = "length"

    def __init__(self, min_chars: int = 1, max_chars: int = 6000,
                 min_turns: int = 2, max_turns: int = 40,
                 require_image: bool = True,
                 require_assistant_nonempty: bool = True):
        self.min_chars = min_chars
        self.max_chars = max_chars
        self.min_turns = min_turns
        self.max_turns = max_turns
        self.require_image = require_image
        self.require_assistant_nonempty = require_assistant_nonempty

    def _run(self, records: Iterable[Record]) -> Iterator[Record]:
        for r in records:
            n_turns = len(r.conversations)
            if n_turns < self.min_turns:
                r.drop_flag("length", "too_few_turns")
            elif n_turns > self.max_turns:
                r.drop_flag("length", "too_many_turns")
            else:
                for t in r.conversations:
                    if len(t.text) < self.min_chars:
                        r.drop_flag("length", "empty_turn")
                        break
                    if len(t.text) > self.max_chars:
                        r.drop_flag("length", "turn_too_long")
                        break
            if self.require_image and not r.all_images():
                r.drop_flag("length", "no_image")
            if self.require_assistant_nonempty:
                assistant_text = " ".join(
                    t.text for t in r.conversations if t.role == "assistant"
                ).strip()
                if not assistant_text:
                    r.drop_flag("length", "no_assistant_response")
            yield r
