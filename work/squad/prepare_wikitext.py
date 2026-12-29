"""WikiText-103 as GPT-2 tokens, byte for byte the files of their data/prepare_data.py (prepare_wikitext103), but written
article by article instead of from one Python list of all ~117M ids (about 4 GB of memory).
  python work/squad/prepare_wikitext.py --out_dir ~/squad_study/wikitext103
  python work/squad/prepare_wikitext.py --selftest      # same bytes as their function, on made-up rows
"""
import argparse
from pathlib import Path

import numpy as np


def write_split(rows, tok, out_path):
    """Their rule: a row starting with ' = ' closes the text gathered so far; each piece is tokenized and followed by EOS."""
    eos, buf, n = tok.eos_token_id, [], 0
    with open(str(out_path) + ".part", "wb") as fh:
        def flush():
            nonlocal n
            ids = tok("".join(buf))["input_ids"] + [eos]
            np.asarray(ids, dtype=np.uint16).tofile(fh)
            n += len(ids)
        for row in rows:
            if row.startswith(" = ") and buf:
                flush()
                buf = []
            buf.append(row)
        if buf:
            flush()
    Path(str(out_path) + ".part").rename(out_path)
    return n


def prepare(out_dir):
    from datasets import load_dataset
    from transformers import AutoTokenizer
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained("gpt2")
    tok.model_max_length = 10**12
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1")
    for split in ("train", "validation", "test"):
        out = out_dir / f"{split}.bin"
        if out.exists():
            print(f"Skipping existing {out}")
            continue
        n = write_split(ds[split]["text"], tok, out)
        print(f"wikitext103/{split}: {n:,} tokens -> {out}", flush=True)


def selftest():
    import sys, tempfile, importlib, random
    import datasets, transformers
    sys.path.insert(0, str(Path(__file__).parent))
    from test_squad import tokenizer
    rng = random.Random(0)
    words = "alpha beta gamma delta river stone 1914 , . ( ) @-@".split()
    rows = []
    for _ in range(300):
        rows.append(rng.choice([" = Title = \n", " = = Section = = \n", "", " =x odd row \n", " " + " ".join(rng.choice(words) for _ in range(30)) + " \n"]))
    tok = tokenizer(rows)
    tmp = Path(tempfile.mkdtemp())
    fake = {s: {"text": rows[i::3]} for i, s in enumerate(("train", "validation", "test"))}
    datasets.load_dataset = lambda *a, **k: fake
    transformers.AutoTokenizer.from_pretrained = lambda *a, **k: tok
    theirs = importlib.import_module("data.prepare_data")
    theirs.prepare_wikitext103(tmp / "theirs")
    prepare(tmp / "ours")
    same = all((tmp / "theirs" / f"{s}.bin").read_bytes() == (tmp / "ours" / f"{s}.bin").read_bytes() for s in fake)
    assert same, "not their files"
    print("WIKITEXT SELF-TEST: 1 check passed (same bytes as their prepare_wikitext103)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=Path)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    selftest() if a.selftest else prepare(a.out_dir.expanduser())
