"""Format validators: does the file exist, does it open, is it a plausible image."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Iterator

from PIL import Image, UnidentifiedImageError

from ..schema import Record
from .base import Stage


class ImageValidator(Stage):
    name = "validate_images"

    def __init__(self, min_wh: int = 32, max_mp: float = 30.0,
                 probe_mode: bool = True):
        self.min_wh = min_wh
        self.max_pixels = int(max_mp * 1_000_000)
        self.probe_mode = probe_mode  # only open headers, don't decode

    def _run(self, records: Iterable[Record]) -> Iterator[Record]:
        for r in records:
            bad_reason = None
            for p in r.all_images():
                if not Path(p).exists():
                    bad_reason = "missing_file"
                    break
                try:
                    with Image.open(p) as im:
                        if self.probe_mode:
                            im.verify()
                            # re-open because verify() consumes the file handle
                            with Image.open(p) as im2:
                                w, h = im2.size
                        else:
                            im.load()
                            w, h = im.size
                except (UnidentifiedImageError, OSError) as e:
                    bad_reason = f"decode_error:{type(e).__name__}"
                    break
                if w < self.min_wh or h < self.min_wh:
                    bad_reason = "too_small"
                    break
                if w * h > self.max_pixels:
                    bad_reason = "too_large"
                    break
            if bad_reason:
                r.drop_flag("validate_images", bad_reason)
            yield r
