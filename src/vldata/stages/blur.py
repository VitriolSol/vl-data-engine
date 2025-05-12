"""Face blurring using OpenCV's Haar cascade.

This is not a privacy guarantee — it's a best-effort mask for obvious faces
so that public datasets don't accidentally contain identifiable people.
Decisions like 'use a stronger detector' or 'route through a PII redactor'
are a deployment concern; this stage is a reasonable default.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Iterator

from ..schema import Record
from .base import Stage


class FaceBlurStage(Stage):
    name = "face_blur"

    def __init__(self, output_root: str | Path = "data/processed/blurred",
                 min_face_px: int = 40, kernel: int = 31):
        self.output_root = Path(output_root)
        self.min_face_px = min_face_px
        self.kernel = kernel if kernel % 2 == 1 else kernel + 1

    def setup(self) -> None:
        import cv2  # noqa: F401 — fail fast
        self._cv2 = __import__("cv2")
        self._cascade = self._cv2.CascadeClassifier(
            self._cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        self.output_root.mkdir(parents=True, exist_ok=True)

    def _blur_one(self, in_path: str) -> str | None:
        cv2 = self._cv2
        img = cv2.imread(in_path)
        if img is None:
            return None
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = self._cascade.detectMultiScale(
            gray, scaleFactor=1.2, minNeighbors=5,
            minSize=(self.min_face_px, self.min_face_px),
        )
        if len(faces) == 0:
            return None  # nothing to do
        for (x, y, w, h) in faces:
            roi = img[y:y + h, x:x + w]
            img[y:y + h, x:x + w] = cv2.GaussianBlur(
                roi, (self.kernel, self.kernel), 0
            )
        out = self.output_root / Path(in_path).name
        cv2.imwrite(str(out), img)
        return str(out)

    def _run(self, records: Iterable[Record]) -> Iterator[Record]:
        for r in records:
            for t in r.conversations:
                new_imgs = []
                for p in t.images:
                    blurred = self._blur_one(p)
                    new_imgs.append(blurred if blurred is not None else p)
                t.images = new_imgs
            yield r
