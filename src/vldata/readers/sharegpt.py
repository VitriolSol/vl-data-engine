"""ShareGPT-style reader.

ShareGPT-like datasets typically have:

    {
        "id": "...",
        "image": "...png"  OR  "images": [...],
        "conversations": [
            {"from": "human", "value": "<image>\nWhat is ..."},
            {"from": "gpt",   "value": "..."}
        ]
    }

We canonicalize to our `Record` format and strip embedded `<image>` placeholders.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterator, List

from ..schema import Record, Turn


_ROLE_MAP = {"human": "user", "gpt": "assistant", "user": "user", "assistant": "assistant"}
_IMG_PLACEHOLDER = re.compile(r"<image>\s*")


def _pick_images(obj: dict) -> List[str]:
    if "images" in obj and obj["images"]:
        return list(obj["images"])
    if "image" in obj and obj["image"]:
        return [obj["image"]]
    return []


def read_sharegpt(path: str | Path, source_tag: str = "sharegpt") -> Iterator[Record]:
    path = Path(path)
    # accept either a single JSON array or a JSONL file — some forks use the latter
    if path.suffix == ".jsonl":
        def _iter():
            with open(path) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        yield json.loads(line)
        data = _iter()
    else:
        with open(path) as f:
            data = json.load(f)
    for obj in data:
        images = _pick_images(obj)
        turns: List[Turn] = []
        first_user_images_assigned = False
        for t in obj["conversations"]:
            role = _ROLE_MAP.get(t.get("from", t.get("role", "user")), "user")
            text = _IMG_PLACEHOLDER.sub("", t.get("value", t.get("text", ""))).strip()
            imgs: List[str] = []
            if role == "user" and not first_user_images_assigned:
                imgs = images
                first_user_images_assigned = True
            turns.append(Turn(role=role, text=text, images=imgs))
        yield Record(
            rec_id=str(obj.get("id", obj.get("rec_id", ""))),
            conversations=turns,
            source=source_tag,
            meta={"original_keys": list(obj.keys())},
        )
