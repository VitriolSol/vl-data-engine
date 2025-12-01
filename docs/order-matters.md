# Why stage order matters

Stage order is not cosmetic — it changes both the runtime of the pipeline
and, in some cases, what ends up in the output.

## Cheap before expensive

The biggest lever by far. If 30% of records fail a simple length filter,
there's no reason to encode them with CLIP first. A good rule of thumb for
the default pipeline:

```
length  →  validate_images  →  dedup_*  →  clip_quality  →  face_blur
```

On a 200k-row LLaVA-style corpus the reordered pipeline ran in ~45 min
on a single A6000, vs 3h+ when I had CLIP before dedup.

## Dedup before quality — usually

If you dedup *after* quality scoring, every duplicate pays the CLIP cost.
The one exception: if your dataset is already deduplicated upstream and you
know there are no near-duplicates, skipping dedup is a free win.

## Face-blur at the end

Face-blur writes new image files. If you run it before validate/dedup you'll
process and save images that end up dropped anyway. Put it at the very end,
right before the sink.

## Image-dedup vs text-dedup

Not strictly commutative. Two records can share an image with different
captions (rare in clean corpora, common in auto-generated ones). Running
image-dedup first keeps one caption per image; text-dedup first keeps one
image per caption. I default to image-dedup first because it's usually the
larger reducer and because duplicate captions on the same image tend to be
near-duplicates of each other anyway.

## When order doesn't matter

Length and validate are commutative — both drop the same records regardless
of order. Keep length first because it's ~100x cheaper.
