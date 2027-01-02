"""Are our WikiText-103 files exactly what their own preparation makes from the real data? (30 December: DeltaNet seed 1234
reached validation perplexity 23.93 against their 30.73, so the study is paused for attribution.) Runs their prepare_wikitext103
into a temporary folder and compares SHA-256 with ours. CPU only, about 10 minutes, about 0.5 GB of temporary disk.
  python work/squad/check_wikitext_data.py ~/squad_study/wikitext103
"""
import hashlib
import shutil
import sys
import tempfile
from pathlib import Path

from data.prepare_data import prepare_wikitext103   # their file, from the FLINT-EGAM folder


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


ours = Path(sys.argv[1]).expanduser()
tmp = Path(tempfile.mkdtemp(dir=Path.home()))
try:
    prepare_wikitext103(tmp)
    same = True
    for split in ("train", "validation", "test"):
        a, b = sha(ours / f"{split}.bin"), sha(tmp / f"{split}.bin")
        same &= a == b
        print(f"{split}: ours {a[:12]}  theirs {b[:12]}  {'SAME' if a == b else 'DIFFERENT'}")
    print("DATA IDENTICAL TO THEIRS" if same else "DATA DIFFERS")
finally:
    shutil.rmtree(tmp)
