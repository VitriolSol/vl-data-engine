"""Quality scoring via CLIP similarity between image and first-turn question.

Dropped records are the ones where the question doesn't mention anything
plausibly in the image. Threshold is generous by default — it mostly catches
the obviously-mislabeled stuff (wrong image paired with wrong caption).
"""
from __future__ import annotations

from typing import Iterable, Iterator

import torch
from PIL import Image

from ..schema import Record
from .base import Stage


class CLIPQuality(Stage):
    name = "clip_quality"

    def __init__(self, model_id: str = "openai/clip-vit-base-patch32",
                 threshold: float = 0.20, device: str = "cuda",
                 batch_size: int = 16):
        self.model_id = model_id
        self.threshold = threshold
        self.device = device
        self.batch_size = batch_size
        self.model = None
        self.proc = None

    def setup(self) -> None:
        from transformers import CLIPModel, CLIPProcessor
        self.model = CLIPModel.from_pretrained(self.model_id).to(self.device).eval()
        self.proc = CLIPProcessor.from_pretrained(self.model_id)

    @torch.no_grad()
    def _score_batch(self, imgs, texts):
        assert self.model is not None
        inp = self.proc(text=texts, images=imgs, return_tensors="pt",
                        padding=True, truncation=True)
        inp = {k: v.to(self.device) for k, v in inp.items()}
        out = self.model(**inp)
        img_f = out.image_embeds / out.image_embeds.norm(dim=-1, keepdim=True)
        txt_f = out.text_embeds / out.text_embeds.norm(dim=-1, keepdim=True)
        # per-row dot product
        return (img_f * txt_f).sum(dim=-1).cpu().tolist()

    def _run(self, records: Iterable[Record]) -> Iterator[Record]:
        batch = []
        for r in records:
            imgs = r.all_images()
            first_user = next((t for t in r.conversations if t.role == "user"), None)
            if not imgs or first_user is None:
                yield r
                continue
            batch.append((r, imgs[0], first_user.text[:200]))
            if len(batch) >= self.batch_size:
                yield from self._flush(batch)
                batch = []
        if batch:
            yield from self._flush(batch)

    def _flush(self, batch):
        imgs = []
        texts = []
        records = [r for (r, _, _) in batch]
        for _, ip, tx in batch:
            try:
                imgs.append(Image.open(ip).convert("RGB"))
                texts.append(tx or " ")
            except Exception:
                imgs.append(Image.new("RGB", (32, 32)))
                texts.append(" ")
        scores = self._score_batch(imgs, texts)
        for r, s in zip(records, scores):
            r.meta["clip_score"] = float(s)
            if s < self.threshold:
                r.drop_flag("clip_quality", "low_score")
            yield r
