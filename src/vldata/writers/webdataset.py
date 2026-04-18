"""Writer that packs records into webdataset-style sharded tars.

Each record becomes a numbered key set:
    000000.json   # record as json (minus embedded image bytes)
    000000.jpg    # first image (or .png, preserving format when possible)

We only pack the first image of a record into the tar for simplicity. Call
sites that need multi-image should override `pack_record`.
"""
from __future__ import annotations

import json
import tarfile
from dataclasses import asdict
from pathlib import Path
from typing import Iterable

from ..schema import Record


class WebDatasetWriter:
    def __init__(self, out_dir: str | Path, shard_size: int = 10_000,
                 prefix: str = "shard"):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.shard_size = shard_size
        self.prefix = prefix
        self._shard_idx = 0
        self._in_shard = 0
        self._tar: tarfile.TarFile | None = None

    def _open_shard(self) -> None:
        path = self.out_dir / f"{self.prefix}-{self._shard_idx:05d}.tar"
        self._tar = tarfile.open(path, mode="w")
        self._in_shard = 0

    def _close_shard(self) -> None:
        if self._tar is not None:
            self._tar.close()
            self._tar = None
            self._shard_idx += 1

    def write_all(self, records: Iterable[Record]) -> int:
        self._open_shard()
        n = 0
        for i, r in enumerate(records):
            if self._in_shard >= self.shard_size:
                self._close_shard()
                self._open_shard()
            self._pack(r, i)
            n += 1
            self._in_shard += 1
        self._close_shard()
        return n

    def _pack(self, r: Record, idx: int) -> None:
        assert self._tar is not None
        key = f"{idx:08d}"
        # json payload
        payload = json.dumps(asdict(r), ensure_ascii=False).encode("utf-8")
        _add_bytes(self._tar, f"{key}.json", payload)
        # all images, preserving suffix (extra images get a .N. infix)
        images = r.all_images()
        for img_idx, ipath in enumerate(images):
            src = Path(ipath)
            suffix = src.suffix.lower().lstrip(".") or "jpg"
            tar_name = (f"{key}.{suffix}" if img_idx == 0
                        else f"{key}.{img_idx}.{suffix}")
            try:
                data = src.read_bytes()
                _add_bytes(self._tar, tar_name, data)
            except FileNotFoundError:
                # missing images shouldn't crash the whole run
                continue


def _add_bytes(tar: tarfile.TarFile, name: str, data: bytes) -> None:
    import io
    info = tarfile.TarInfo(name=name)
    info.size = len(data)
    tar.addfile(info, io.BytesIO(data))


def write_webdataset(records: Iterable[Record], out_dir: str | Path,
                     shard_size: int = 10_000, prefix: str = "shard") -> int:
    return WebDatasetWriter(out_dir, shard_size, prefix).write_all(records)
