from vldata.pipeline import run_pipeline
from vldata.schema import Record, Turn
from vldata.stages.length import LengthFilter


def _rec(rid, text="answer", image="x.jpg", nturns=2):
    turns = [Turn(role="user", text="q", images=[image] if image else [])]
    if nturns >= 2:
        turns.append(Turn(role="assistant", text=text))
    return Record(rec_id=rid, conversations=turns)


def test_pipeline_charges_drops_to_first_flagger(tmp_path):
    # two records: one has empty assistant, one is fine.
    # length filter must drop the empty one, validator must not double-count.
    from vldata.stages.validate import ImageValidator

    src = iter([
        _rec("bad", text=""),   # length should drop
        _rec("ok",  text="good"),
    ])
    # image validator will also complain because files don't exist, but it
    # should not see the first record (already dropped by length).
    stages = [LengthFilter(require_image=False), ImageValidator()]

    kept = []
    def sink(stream):
        kept.extend(stream)
        return len(kept)

    report = run_pipeline(src, stages, sink)
    assert report.n_in == 2
    # length flagged one, validator flagged one (ok's missing image)
    length_stats = next(s for s in report.stage_stats if s.name == "length")
    val_stats = next(s for s in report.stage_stats if s.name == "validate_images")
    assert length_stats.n_dropped == 1
    assert val_stats.n_dropped == 1
