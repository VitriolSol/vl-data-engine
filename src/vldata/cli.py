"""CLI: `vldata run --config pipeline.yaml`."""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import yaml

from .pipeline import run_pipeline
from .schema import Record
from .stages.base import Stage


def _load_source(cfg: dict):
    kind = cfg["kind"]
    if kind == "jsonl":
        from .readers.jsonl import read_jsonl
        return read_jsonl(cfg["path"])
    if kind == "sharegpt":
        from .readers.sharegpt import read_sharegpt
        return read_sharegpt(cfg["path"], source_tag=cfg.get("source_tag", "sharegpt"))
    if kind == "llava":
        from .readers.llava import read_llava
        return read_llava(cfg["path"], image_root=cfg.get("image_root", ""),
                          source_tag=cfg.get("source_tag", "llava"))
    raise ValueError(f"unknown source kind: {kind}")


def _load_stage(cfg: dict) -> Stage:
    kind = cfg["kind"]
    params = {k: v for k, v in cfg.items() if k != "kind"}
    if kind == "length":
        from .stages.length import LengthFilter
        return LengthFilter(**params)
    if kind == "validate_images":
        from .stages.validate import ImageValidator
        return ImageValidator(**params)
    if kind == "dedup_images":
        from .stages.dedupe import ImageHashDedup
        return ImageHashDedup(**params)
    if kind == "dedup_text":
        from .stages.dedupe import TextMinHashDedup
        return TextMinHashDedup(**params)
    if kind == "clip_quality":
        from .stages.quality import CLIPQuality
        return CLIPQuality(**params)
    if kind == "face_blur":
        from .stages.blur import FaceBlurStage
        return FaceBlurStage(**params)
    raise ValueError(f"unknown stage kind: {kind}")


def _build_sink(cfg: dict):
    kind = cfg["kind"]
    if kind == "jsonl":
        from .writers.jsonl import write_jsonl
        return lambda stream: write_jsonl(stream, cfg["path"])
    if kind == "webdataset":
        from .writers.webdataset import write_webdataset
        return lambda stream: write_webdataset(stream, cfg["out_dir"],
                                               shard_size=cfg.get("shard_size", 10_000),
                                               prefix=cfg.get("prefix", "shard"))
    raise ValueError(f"unknown sink kind: {kind}")


def cmd_run(args):
    cfg = yaml.safe_load(Path(args.config).read_text())
    source = _load_source(cfg["source"])
    stages = [_load_stage(s) for s in cfg.get("stages", [])]
    sink = _build_sink(cfg["sink"])
    report = run_pipeline(source, stages, sink)
    print(f"in={report.n_in} out={report.n_out}")
    for s in report.stage_stats:
        print(f"  [{s.name}] in={s.n_in} out={s.n_out} dropped={s.n_dropped} "
              f"reasons={dict(s.per_reason)}")
    if args.report:
        Path(args.report).write_text(json.dumps({
            "n_in": report.n_in,
            "n_out": report.n_out,
            "stages": [asdict(s) for s in report.stage_stats],
        }, indent=2))
    return 0


def main(argv=None):
    argv = argv or sys.argv[1:]
    p = argparse.ArgumentParser(prog="vldata")
    sub = p.add_subparsers(dest="cmd", required=True)

    rp = sub.add_parser("run", help="run a pipeline from a YAML config")
    rp.add_argument("--config", required=True)
    rp.add_argument("--report", default=None, help="where to dump a JSON report")
    rp.set_defaults(func=cmd_run)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
