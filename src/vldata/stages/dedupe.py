"""Deduplication stages — image perceptual hashing + text minhash."""
from __future__ import annotations

from collections import defaultdict
from typing import Iterable, Iterator, Set

from PIL import Image

from ..schema import Record
from .base import Stage


class ImageHashDedup(Stage):
    """Drops records whose image hashes collide with a previously-seen hash.

    Uses `imagehash.phash` by default — tolerant to mild compression / resize.

    Memory grows linearly with the number of unique images seen. For datasets
    north of ~1M images you probably want a LSH-based variant; this is plenty
    for the <500k instruction-tune corpora I've been using.
    """
    name = "dedup_images"

    def __init__(self, hash_size: int = 8, hamming_threshold: int = 3,
                 kind: str = "phash"):
        import imagehash  # noqa: F401 — fail fast if missing
        self.hash_size = hash_size
        self.hamming_threshold = hamming_threshold
        self.kind = kind
        # keep the raw int as well as ImageHash — hamming on the packed int is
        # ~4x faster for the early-exit majority of non-duplicates
        self._seen: list = []
        self._seen_ints: list[int] = []

    def _hash_one(self, path: str):
        import imagehash
        fn = {"phash": imagehash.phash,
              "dhash": imagehash.dhash,
              "ahash": imagehash.average_hash}[self.kind]
        with Image.open(path) as im:
            return fn(im.convert("RGB"), hash_size=self.hash_size)

    def _collides(self, h) -> bool:
        h_int = int(str(h), 16)
        thr = self.hamming_threshold
        for prev_int in self._seen_ints:
            if bin(h_int ^ prev_int).count("1") <= thr:
                return True
        return False

    def _run(self, records: Iterable[Record]) -> Iterator[Record]:
        for r in records:
            imgs = r.all_images()
            if not imgs:
                yield r
                continue
            collided = False
            new_hashes = []
            for p in imgs:
                try:
                    h = self._hash_one(p)
                except Exception:
                    # leave validation to the image validator stage
                    continue
                if self._collides(h):
                    collided = True
                    break
                new_hashes.append(h)
            if collided:
                r.drop_flag("dedup_images", "near_duplicate")
            else:
                self._seen.extend(new_hashes)
                self._seen_ints.extend(int(str(h), 16) for h in new_hashes)
            yield r


class TextMinHashDedup(Stage):
    """Drops records whose assistant-turn text has >= `jaccard_threshold`
    Jaccard overlap with a previously-seen record.

    Pure-python MinHash; fine up to maybe a few hundred thousand records.
    """
    name = "dedup_text"

    def __init__(self, num_perm: int = 128, shingle_size: int = 5,
                 jaccard_threshold: float = 0.85):
        self.num_perm = num_perm
        self.shingle_size = shingle_size
        self.jaccard_threshold = jaccard_threshold
        self._seen_sigs: list = []

    def _shingles(self, text: str) -> Set[str]:
        text = text.lower()
        n = self.shingle_size
        return {text[i:i + n] for i in range(max(0, len(text) - n + 1))}

    def _signature(self, shingles: Set[str]) -> list[int]:
        import hashlib
        sig = [float("inf")] * self.num_perm
        for sh in shingles:
            for i in range(self.num_perm):
                # cheap family of independent hashes: salt + hash
                h = int(hashlib.blake2b(
                    (str(i) + "|" + sh).encode(), digest_size=8
                ).hexdigest(), 16)
                if h < sig[i]:
                    sig[i] = h
        return sig

    def _jaccard_est(self, a: list[int], b: list[int]) -> float:
        if not a:
            return 0.0
        eq = sum(1 for x, y in zip(a, b) if x == y)
        return eq / len(a)

    def _run(self, records: Iterable[Record]) -> Iterator[Record]:
        for r in records:
            text = " ".join(t.text for t in r.conversations if t.role == "assistant")
            if not text:
                yield r
                continue
            shingles = self._shingles(text)
            if not shingles:
                yield r
                continue
            sig = self._signature(shingles)
            dup = False
            for prev in self._seen_sigs:
                if self._jaccard_est(sig, prev) >= self.jaccard_threshold:
                    dup = True
                    break
            if dup:
                r.drop_flag("dedup_text", "near_duplicate")
            else:
                self._seen_sigs.append(sig)
            yield r
