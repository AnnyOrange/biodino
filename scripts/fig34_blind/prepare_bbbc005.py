"""Trusted-side preparation of the complete BBBC005 zero-shot count set."""
import argparse
import hashlib
import io
import json
import secrets
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "outputs/02_eval_runs/unified_paper/results/gpfm/global/bbbc005/sample_manifest.json"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main(out, max_side=768):
    source = json.loads(MANIFEST.read_text())
    records = source["test"]
    out.mkdir(parents=True, exist_ok=False, mode=0o700)
    public, private = out / "public", out / "private"
    public.mkdir()
    private.mkdir(mode=0o700)
    hashes, gold, indices = {}, {}, {}
    for index, (path, target) in enumerate(records):
        with Image.open(path) as original:
            image = ImageOps.exif_transpose(original).convert("L")
            scale = min(1.0, max_side / max(image.size))
            if scale < 1:
                image = image.resize((round(image.width * scale), round(image.height * scale)),
                                     Image.Resampling.LANCZOS)
            clean = Image.new("L", image.size)
            clean.putdata(list(image.getdata()))
            buf = io.BytesIO()
            clean.save(buf, format="PNG", optimize=False)
        name = secrets.token_hex(12) + ".png"
        data = buf.getvalue()
        (public / name).write_bytes(data)
        hashes[name] = digest(data)
        gold[name] = int(round(float(target)))
        indices[name] = index
    plan = dict(task="bbbc005", labels=[], arms={"zero": []}, queries=list(gold),
                hashes=hashes, output_key="count",
                protocol="official committed group-split test set",
                source_manifest_sha256=digest(MANIFEST.read_bytes()))
    raw = json.dumps(plan, indent=2).encode()
    (public / "plan.json").write_bytes(raw)
    key = dict(plan_sha256=digest(raw), labels=[], gold=gold, source_index=indices,
               audit=dict(task="bbbc005", n=len(gold), max_side=max_side,
                          source_manifest_sha256=plan["source_manifest_sha256"]))
    (private / "key.json").write_text(json.dumps(key, indent=2))
    print(json.dumps(key["audit"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--max-side", type=int, default=768)
    args = parser.parse_args()
    main(args.out, args.max_side)
