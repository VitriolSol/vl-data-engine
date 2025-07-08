from vldata.schema import Record, Turn
from vldata.stages.length import LengthFilter


def _rec(text="hello world", image="x.jpg"):
    return Record(
        rec_id="r",
        conversations=[
            Turn(role="user", text="question", images=[image] if image else []),
            Turn(role="assistant", text=text),
        ],
    )


def test_length_require_image():
    f = LengthFilter(require_image=True)
    r1 = _rec(image=None)
    out = list(f.process([r1]))
    assert out[0].is_dropped()


def test_length_keeps_reasonable():
    f = LengthFilter(require_image=True)
    r1 = _rec()
    out = list(f.process([r1]))
    assert not out[0].is_dropped()


def test_length_drops_overlong():
    f = LengthFilter(max_chars=10)
    r = _rec(text="x" * 200)
    out = list(f.process([r]))
    assert out[0].is_dropped()
