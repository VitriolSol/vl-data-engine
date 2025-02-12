"""Reader for our canonical JSONL representation.

Each line is a JSON object matching `schema.Record`:

    {"rec_id": "...", "source": "...", "conversations": [
        {"role": "user", "text": "...", "images": ["path/to/img.jpg"]},
        {"role": "assistant", "text": "..."}
    ], "meta": {...}}
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

from ..schema import Record, Turn


def read_jsonl(path: str | Path) -> Iterator[Record]:
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            turns = [Turn(**t) for t in obj.get("conversations", [])]
            yield Record(
                rec_id=obj["rec_id"],
                conversations=turns,
                source=obj.get("source", ""),
                meta=obj.get("meta", {}),
                flags=obj.get("flags", {}),
            )
