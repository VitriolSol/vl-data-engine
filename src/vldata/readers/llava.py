"""LLaVA-instruct style reader.

Very similar to ShareGPT but the image path is keyed as `image` (singular) and
assumed to live under a separate image-root directory.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

from ..schema import Record, Turn


def read_llava(path: str | Path, image_root: str | Path = "",
               source_tag: str = "llava-instruct") -> Iterator[Record]:
    image_root = Path(image_root) if image_root else None
    with open(path) as f:
        data = json.load(f)
    for obj in data:
        image = obj.get("image")
        image_paths = []
        if image:
            p = Path(image)
            if image_root is not None and not p.is_absolute():
                p = image_root / p
            image_paths.append(str(p))

        turns = []
        first = True
        for t in obj["conversations"]:
            role = "user" if t["from"] in ("human", "user") else "assistant"
            text = t["value"].replace("<image>", "").strip()
            imgs = image_paths if (role == "user" and first) else []
            if imgs:
                first = False
            turns.append(Turn(role=role, text=text, images=imgs))
        yield Record(
            rec_id=str(obj.get("id", "")),
            conversations=turns,
            source=source_tag,
        )
