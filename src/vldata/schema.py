"""Internal data schema.

Everything in the pipeline is a `Record`. Readers convert whatever on-disk
format you have into Records, stages transform Records, and the writer dumps
them back. This keeps the stages agnostic to whether you're processing
ShareGPT, LLaVA, or something custom.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class Turn:
    role: str       # "user" | "assistant"
    text: str
    # images attached to this turn (paths). Most datasets attach only to user turns.
    images: List[str] = field(default_factory=list)


@dataclass
class Record:
    rec_id: str
    conversations: List[Turn]
    source: str = ""                        # free-form tag, e.g. "llava-instruct"
    meta: dict = field(default_factory=dict)
    # stages annotate these as they run; we don't drop any input fields
    flags: dict = field(default_factory=dict)

    def all_images(self) -> List[str]:
        out: List[str] = []
        for t in self.conversations:
            out.extend(t.images)
        return out

    def all_text(self) -> str:
        return "\n".join(t.text for t in self.conversations)

    def drop_flag(self, name: str, reason: str = "") -> None:
        self.flags[name] = reason or True

    def is_dropped(self) -> bool:
        return any(v for v in self.flags.values())
