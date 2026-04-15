# VL-Data-Engine

![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)


A small pipeline for cleaning vision-language instruction-tuning data.

Takes a messy ShareGPT / LLaVA-style JSON dump in, streams it through a sequence of stages (format validate → length filter → dedup → quality filter → face blur → shard-pack), and writes out a webdataset or a clean JSONL.

Built this because every cleanup notebook I had was slightly different and they all fell apart when the next dataset showed up. Having a declarative pipeline with a `report.json` that actually tells you *why* 30% of your data got dropped turned out to be much more useful than me copy-pasting filter cells.

## At a glance

```
source → length → validate_images → dedup_images → dedup_text → clip_quality → face_blur → sink
```

Every stage is optional. Stage order matters — the config runs top-to-bottom, so cheap filters go first.

## Install

```bash
pip install -e .

# Optional extras:
pip install imagehash              # for dedup_images
pip install transformers torch     # for clip_quality
pip install opencv-python          # for face_blur
```

## Run a pipeline

```bash
vldata run --config configs/pipeline.yaml --report runs/report.json
```

Example output:

```
in=82376 out=38910
  [length] in=82376 out=80441 dropped=1935 reasons={'empty_turn': 1420, 'no_image': 515}
  [validate_images] in=80441 out=79020 dropped=1421 reasons={'missing_file': 982, 'decode_error:OSError': 281, 'too_small': 158}
  [dedup_images] in=79020 out=65211 dropped=13809 reasons={'near_duplicate': 13809}
  [dedup_text] in=65211 out=59874 dropped=5337 reasons={'near_duplicate': 5337}
  [clip_quality] in=59874 out=51220 dropped=8654 reasons={'low_score': 8654}
  [face_blur] in=51220 out=51220 dropped=0
```

## Stages

| Stage              | What it does                                                | Needs                         |
|--------------------|-------------------------------------------------------------|-------------------------------|
| `length`           | drop records too short/long or without images               | —                             |
| `validate_images`  | drop records whose images don't open or are too small/big   | Pillow                        |
| `dedup_images`     | drop records whose pHash is within `hamming_threshold`      | imagehash                     |
| `dedup_text`       | drop records whose assistant text is a MinHash near-dup     | —                             |
| `clip_quality`     | drop records with low CLIP image–question alignment         | transformers, torch           |
| `face_blur`        | gaussian-blur obvious faces into a new output directory     | opencv-python                 |

## Writing a stage

```python
from vldata.stages.base import Stage

class MyRule(Stage):
    name = "my_rule"

    def _run(self, records):
        for r in records:
            if "badword" in r.all_text():
                r.drop_flag("my_rule", "contains_badword")
            yield r
```

Then add to the config:

```yaml
stages:
  - kind: my_rule
```

(and wire it into `cli._load_stage` if you want it available via YAML — or just build the pipeline in Python directly if that feels lighter.)

## Sinks

- `jsonl` — one record per line, canonical schema
- `webdataset` — sharded tars (`{key}.json` + `{key}.jpg`), works with any webdataset-style loader

## Schema

```python
Record:
  rec_id: str
  source: str            # "sharegpt" / "llava-instruct" / ...
  conversations: List[Turn]
  meta: dict
  flags: dict            # populated by stages

Turn:
  role: "user" | "assistant"
  text: str
  images: List[str]      # paths (resolved absolute by the reader)
```

## License

MIT.
