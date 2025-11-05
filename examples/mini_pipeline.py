"""Pipeline-in-python example — no YAML, no CLI.

Useful when you want to swap one stage for something custom without plumbing
it through the config loader.
"""
from pathlib import Path

from vldata.pipeline import run_pipeline
from vldata.readers.jsonl import read_jsonl
from vldata.stages.length import LengthFilter
from vldata.stages.validate import ImageValidator
from vldata.writers.jsonl import write_jsonl


def main(src: str = "data/raw/in.jsonl", dst: str = "data/processed/out.jsonl") -> None:
    stages = [
        LengthFilter(min_chars=1, max_chars=4000, require_image=True),
        ImageValidator(min_wh=64),
    ]
    report = run_pipeline(
        source=read_jsonl(src),
        stages=stages,
        sink=lambda stream: write_jsonl(stream, dst),
    )
    print(f"kept {report.n_out}/{report.n_in}")
    for s in report.stage_stats:
        print(f"  {s.name}: dropped {s.n_dropped} ({dict(s.per_reason)})")


if __name__ == "__main__":
    main()
