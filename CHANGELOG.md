# Changelog

## 0.2.0 — 2025-11
- webdataset writer packs all images per record
- Python-only pipeline example
- Docs: stage ordering

## 0.1.0 — 2025-09
- Schema + readers (jsonl, sharegpt, llava-instruct)
- Stages: length, validate_images, dedup_images, dedup_text, clip_quality, face_blur
- Writers: jsonl, webdataset
- CLI + YAML configs
- Packed-int hamming cache for ~4x faster image dedup
