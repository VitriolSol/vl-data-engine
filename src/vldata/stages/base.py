from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, Iterator

from ..schema import Record


@dataclass
class StageStats:
    name: str
    n_in: int = 0
    n_out: int = 0
    n_dropped: int = 0
    per_reason: Dict[str, int] = field(default_factory=dict)

    def note_drop(self, reason: str) -> None:
        self.n_dropped += 1
        self.per_reason[reason] = self.per_reason.get(reason, 0) + 1


class Stage:
    """A pipeline stage. Streams records in, streams records out.

    A stage can drop records by calling `record.drop_flag(name, reason)` and
    then `yield`ing them anyway — the caller decides whether dropped records
    flow to the next stage. Most stages drop eagerly for efficiency.
    """

    name: str = "<unnamed>"
    drop_on_flag: bool = True

    def setup(self) -> None:
        pass

    def teardown(self) -> None:
        pass

    def process(self, records: Iterable[Record]) -> Iterator[Record]:
        self.setup()
        try:
            yield from self._run(records)
        finally:
            self.teardown()

    def _run(self, records: Iterable[Record]) -> Iterator[Record]:
        raise NotImplementedError
