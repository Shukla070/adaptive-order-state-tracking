"""Checks study.py's order of steps and its files, with every step replaced by a stand-in that writes what the real
step writes (the real steps need the GPU). python work/squad/test_study.py [--broken no_symlink|lr_on_validation|no_mkdir|smoke_keeps]"""
import argparse, json, sys, tempfile
from pathlib import Path
import study

ap = argparse.ArgumentParser(); ap.add_argument("--broken"); b = ap.parse_args().broken
log = []
HELD = {"1e-4": 10.0, "3e-4": 14.0, "1e-3": 12.0}


def fake(args, logfile, tries=20):
    script, rest = Path(args[0]).name, args[1:]
    kv = {rest[i]: rest[i + 1] for i in range(len(rest) - 1) if rest[i].startswith("--")}
    if script == "pretrain.py":
        out = Path(kv["--out_dir"]); out.mkdir(parents=True, exist_ok=True)
        (out / "final.pt").write_text("x"); (out / "summary.json").write_text(json.dumps({"final_val": {"ppl": 30.0}}))
        log.append(("pretrain", kv["--model"], kv["--seed"]))
    elif rest[0] == "finetune":
        out = Path(kv["--out"]); out.mkdir(parents=True, exist_ok=True); (out / "finetuned.pt").write_text("x")
        log.append(("finetune", kv["--model"], kv["--seed"], kv["--lr"], out.name))
    else:
        ck = Path(kv["--checkpoint"]); sp = kv["--split"]
        lr = ck.parent.name.replace("ft_lr", "")
        em = HELD.get(lr, 0.0) if sp == "heldout" else 18.0
        (ck.parent / f"scores_{sp}.json").write_text(json.dumps({"exact_match": em, "f1": em + 8}))
        log.append(("evaluate", kv["--model"], sp, ck.parent.name))


real_call = study.call
study.call = fake
if b == "no_mkdir":                  # the log's folder is not created (the fault of 29 December)
    class NoMkdir(type(Path())):
        def mkdir(self, *a, **k):
            pass
    study.Path = NoMkdir
if b == "smoke_keeps":               # the smoke continues an earlier smoke instead of starting afresh
    study.shutil.rmtree = lambda *a, **k: None
if b == "lr_on_validation":          # the learning rate chosen on the validation questions
    ev = study.evaluate
    study.evaluate = lambda root, m, ckpt, split, extra=(): ev(root, m, ckpt, "validation" if split == "heldout" else split, extra)
if b == "no_symlink":
    study.os.symlink = lambda *a: None
root = Path(tempfile.mkdtemp())
sys.argv = ["study.py", "--root", str(root), "--seeds", "1234,1235"]
study.main()
n = 0
assert log[0] == ("pretrain", "deltanet", "1234")
assert [x[3] for x in log[1:7] if x[0] == "finetune"] == ["1e-4", "3e-4", "1e-3"]
assert all(x[2] == "heldout" for x in log[1:7] if x[0] == "evaluate"), "learning rate chosen on validation"
n += 1
assert json.loads((root / "chosen_lr.json").read_text())["lr"] == "3e-4"
assert all(x[3] == "3e-4" for x in log[7:] if x[0] == "finetune")
n += 1
assert (root / "runs/deltanet_s1234/ft/finetuned.pt").exists(), "DeltaNet seed 1234 has no fine-tuned model"
assert not any(x[0] == "finetune" and x[1] == "deltanet" and x[2] == "1234" and x[4] == "ft" for x in log), "fine-tuned twice"
n += 1
pre = [x for x in log if x[0] == "pretrain"]
assert [(x[1], x[2]) for x in pre] == [(m, s) for s in ("1234", "1235") for m in study.MODELS]
assert sum(1 for x in log if x[0] == "evaluate" and x[2] == "validation") == 8
n += 1
k = len(log); study.main(); assert len(log) == k, "finished steps were run again"
n += 1
# the real runner, on a log whose folder does not exist yet (the full study's runs/ and the smoke's smoke/ are new folders)
t = Path(tempfile.mkdtemp())
(t / "ok.py").write_text("print('step ran')")
try:
    real_call([str(t / "ok.py")], t / "new_folder" / "deeper" / "step.log")
    ok = "step ran" in (t / "new_folder" / "deeper" / "step.log").read_text()
except (FileNotFoundError, SystemExit):
    ok = False
assert ok, "the runner cannot write a log in a new folder"
n += 1
# the smoke: everything under smoke/, nothing in runs/, a fresh start each time, 60 fine-tuning steps
r2 = Path(tempfile.mkdtemp())
(r2 / "smoke").mkdir(); (r2 / "smoke" / "old_marker").write_text("from an earlier smoke")
k = len(log)
study.smoke(r2)
sm = log[k:]
assert not (r2 / "runs").exists() and not (r2 / "smoke" / "old_marker").exists(), "smoke did not start afresh"
assert [x[1] for x in sm if x[0] == "pretrain"] == study.MODELS and all(x[4].endswith("_ft") for x in sm if x[0] == "finetune")
assert all((r2 / "smoke" / f"{study.tag(m)}_ft" / "scores_validation.json").exists() for m in study.MODELS)
n += 1
print(f"STUDY SELF-TEST: {n} checks passed" + (f" (broken {b} NOT caught)" if b else ""))
