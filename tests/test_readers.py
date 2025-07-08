import json
from pathlib import Path

from vldata.readers.jsonl import read_jsonl
from vldata.readers.sharegpt import read_sharegpt
from vldata.readers.llava import read_llava


def test_jsonl_roundtrip(tmp_path: Path):
    p = tmp_path / "x.jsonl"
    with open(p, "w") as f:
        f.write(json.dumps({
            "rec_id": "a",
            "source": "t",
            "conversations": [
                {"role": "user", "text": "hi", "images": ["x.jpg"]},
                {"role": "assistant", "text": "hello"}
            ],
            "meta": {"foo": 1},
        }) + "\n")
    recs = list(read_jsonl(p))
    assert len(recs) == 1
    assert recs[0].rec_id == "a"
    assert len(recs[0].conversations) == 2
    assert recs[0].conversations[0].images == ["x.jpg"]


def test_sharegpt_strips_image_placeholder(tmp_path: Path):
    p = tmp_path / "sg.json"
    p.write_text(json.dumps([{
        "id": "1",
        "image": "cat.jpg",
        "conversations": [
            {"from": "human", "value": "<image>\nwhat is it"},
            {"from": "gpt", "value": "a cat"},
        ]
    }]))
    recs = list(read_sharegpt(p))
    assert recs[0].conversations[0].text == "what is it"
    assert recs[0].conversations[0].images == ["cat.jpg"]


def test_llava_image_root_prefix(tmp_path: Path):
    p = tmp_path / "lv.json"
    p.write_text(json.dumps([{
        "id": "1",
        "image": "coco/0001.jpg",
        "conversations": [
            {"from": "human", "value": "<image> describe"},
            {"from": "gpt", "value": "..."},
        ]
    }]))
    recs = list(read_llava(p, image_root="/data"))
    assert recs[0].conversations[0].images == ["/data/coco/0001.jpg"]
