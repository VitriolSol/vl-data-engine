"""Stitches a source + list of stages + sink together."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterator, List

from tqdm import tqdm

from .schema import Record
from .stages.base import Stage, StageStats


@dataclass
class RunReport:
    stage_stats: List[StageStats] = field(default_factory=list)
    n_in: int = 0
    n_out: int = 0


def run_pipeline(source: Iterator[Record], stages: List[Stage],
                 sink: Callable[[Iterator[Record]], int],
                 progress: bool = True) -> RunReport:
    report = RunReport()

    def count_in(src):
        for r in src:
            report.n_in += 1
            yield r

    stream = count_in(source)
    if progress:
        stream = tqdm(stream, desc="in")
    for stage in stages:
        stats = StageStats(name=stage.name)
        stream = _wrap(stage, stream, stats, drop_on_flag=stage.drop_on_flag)
        report.stage_stats.append(stats)
    report.n_out = sink(stream)
    return report


def _wrap(stage: Stage, stream, stats: StageStats, drop_on_flag: bool):
    for r in stage.process(stream):
        stats.n_in += 1
        # only count a drop if *this* stage is the one that flagged it —
        # otherwise downstream stages double-count the same record
        flagged_by_me = stage.name in r.flags
        if drop_on_flag and flagged_by_me:
            stats.note_drop(str(r.flags[stage.name]))
            continue
        if drop_on_flag and r.is_dropped():
            # flagged by an earlier stage — don't propagate, don't recount
            continue
        stats.n_out += 1
        yield r
