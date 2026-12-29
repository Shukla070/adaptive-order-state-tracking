"""Run YAIB for one chosen repetition of its cross-validation, so that a long run can stop and continue.

YAIB can train the first N repetitions but cannot start at a later one. This calls YAIB's own main() with the outer loop
restricted to one repetition; the split of patients depends only on the seed and the repetition, so it is YAIB's own.
YAIB sets the random seed once at the start; here that happens at the start of every repetition.

tune.py and final.py use this script since 28 December in place of one_repetition.py. It also continues an interrupted run:
the newest run in the same log folder is picked up, a finished fold is kept, and an unfinished one goes on from the last
complete epoch (weights, optimizer, early stopping). YAIB itself saves only at a new best epoch, so this script also saves
resume.ckpt after every epoch; a run begun without it goes on from its best epoch. Only the order of the training examples
(and dropout) after the interruption differs from an uninterrupted run.
Usage (YAIB folder): uv run python <repo>/work/yaib/continue_repetition.py <0-4> <icu-benchmarks arguments>
"""
import builtins
import json
import os
import shutil
import sys
from pathlib import Path

import torch
from icu_benchmarks import cross_validation, run
from icu_benchmarks.models import train
from pytorch_lightning.callbacks import Checkpoint

SETTINGS = "command.json"      # the arguments of the run, to refuse continuing a run made with other ones
calls = 0


def only_this_repetition(n):
    """The first range() in execute_repeated_cv is the loop over repetitions; every later one is over folds."""
    global calls
    calls += 1
    if calls == 1:
        if not 0 <= rep < n:
            raise ValueError(f"repetition {rep} is not in 0..{n - 1}")
        return [rep]
    return builtins.range(n)


def run_dir(log_dir, *args, **kwargs):
    """The newest run in this folder, to continue it; a new one if there is none."""
    old = sorted(Path(log_dir).glob("20*"))
    if old:
        made_with = old[-1] / SETTINGS          # runs begun before 28 December have no such file
        if made_with.exists() and json.loads(made_with.read_text()) != sys.argv[1:]:
            sys.exit(f"STOPPED: {old[-1]} was made with other settings")
        print(f"CONTINUING {old[-1]}", flush=True)
        return old[-1]
    new = make_run_dir(log_dir, *args, **kwargs)
    (new / SETTINGS).write_text(json.dumps(sys.argv[1:]))
    return new


def train_or_keep(data, log_dir, **kwargs):
    """Keep a fold that YAIB has finished (durations.json is its last file); clear one that cannot be continued."""
    if (log_dir / "durations.json").exists() and (log_dir / "test_metrics.json").exists():
        print(f"KEPT {log_dir.name}", flush=True)
        return json.loads((log_dir / "test_metrics.json").read_text())["loss"]
    if last_epoch(log_dir) is None:
        shutil.rmtree(log_dir)
        log_dir.mkdir()
    return train_fold(data, log_dir=log_dir, **kwargs)


class SaveEveryEpoch(Checkpoint):
    """Early stopping and YAIB's best checkpoint are updated in the same hook; Lightning runs Checkpoint callbacks last and in
    the order they were added, so the state saved here already includes both."""
    def on_train_epoch_end(self, trainer, model):
        path = os.path.join(trainer.checkpoint_callback.dirpath, "resume")
        trainer.save_checkpoint(path + ".part")
        os.replace(path + ".part", path + ".ckpt")


def last_epoch(folder):
    """(path, content) of the newest checkpoint; None if it is missing, damaged, or older than the best one."""
    path = next((folder / n for n in ("resume.ckpt", "last.ckpt") if (folder / n).exists()), None)
    if path is None:
        return None
    try:
        last = torch.load(path, map_location="cpu", weights_only=False)     # our own file; it holds YAIB's classes
        best = torch.load(callback(last, "ModelCheckpoint")["best_model_path"], map_location="cpu", weights_only=False)
        return (path, last) if best["global_step"] <= last["global_step"] else None
    except Exception as e:
        print(f"{folder.name}: checkpoint not usable ({type(e).__name__}), the fold starts again", flush=True)
        return None


def callback(checkpoint, name):
    return next(v for k, v in checkpoint["callbacks"].items() if k.startswith(name))


def fit(self, model, **kwargs):
    self.callbacks.append(SaveEveryEpoch())
    folder = Path(self.checkpoint_callback.dirpath)
    found = last_epoch(folder)
    if found is None:
        return trainer_fit(self, model, **kwargs)
    path, last = found
    stop = callback(last, "EarlyStopping")
    if stop["wait_count"] >= stop["patience"]:      # training was over; only the scoring is missing
        print(f"{folder.name} was trained to the end, epoch {last['epoch'] + 1}", flush=True)
        self.checkpoint_callback.load_state_dict(callback(last, "ModelCheckpoint"))
        model.configure_optimizers()                # so that YAIB records the learning rate, as after training
        return None
    print(f"CONTINUING {folder.name} after epoch {last['epoch'] + 1}", flush=True)
    return trainer_fit(self, model, **{**kwargs, "ckpt_path": str(path), "weights_only": False})


if __name__ == "__main__":
    rep = int(sys.argv[1])
    sys.argv = ["icu-benchmarks"] + sys.argv[2:]
    make_run_dir, train_fold, trainer_fit = run.create_run_dir, cross_validation.train_common, train.Trainer.fit
    cross_validation.range = only_this_repetition
    run.create_run_dir = run_dir
    cross_validation.train_common = train_or_keep
    train.Trainer.fit = fit
    run.main(tuple(sys.argv[1:]))
