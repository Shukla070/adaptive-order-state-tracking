"""MedState: live medication and infusion status, served locally on this laptop (RUN LOCALLY ONLY).

Loads the selected stays written by work/clinic_export.py, the trained medication and infusion models saved by the
benchmark sweep (work/state_bench_train.py), and serves the screen in work/clinic_ui.html at http://127.0.0.1:8765
(bound to this computer only; no outside connection is made).

At every moment of a stay the models read the stay's events up to that moment, built exactly as the benchmark builds
its streams, and answer: is each medicine started so far still being given; is a warfarin bleeding-risk interaction
active; at what dose level is each ICU infusion running. The order record's own answer is kept beside each one for the
verification view.

Model choice: for each of the two models (medicines, ICU infusions), the [2,1] run with the median validation score
(not the best run), from results/state_bench_sweep.json; --med_ckpt / --icu_ckpt override.

    python work/clinic_app.py --selftest
    python work/clinic_app.py               # then open http://127.0.0.1:8765
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import copy
import http.server
import json
import math
import os
import random
import statistics
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import state_bench_build as B      # noqa: E402
import state_bench_train as ST     # noqa: E402

MUTANT = None                      # set only by the self-test
HOST, PORT = "127.0.0.1", 8765
PATIENTS = os.path.expanduser("~/mimic_task/clinic/patients.json")
STREAMS = B.OUT_DIR
SWEEP = os.path.join(REPO, "results", "state_bench_sweep.json")
BUILD = os.path.join(REPO, "results", "state_bench_build_v2.json")
UI = os.path.join(HERE, "clinic_ui.html")
STATIC = os.path.join(HERE, "clinic_static")          # the font (SIL Open Font License), served from this computer
STATIC_TYPES = {".woff2": "font/woff2", ".txt": "text/plain; charset=utf-8"}
H = B.H
LEVEL = {"B1": "Low", "B2": "Moderate", "B3": "High", "B4": "Very high", "OFF": "Off"}
CHECK_BELOW = 0.80                 # certainty under this is flagged "check"
OPEN_H = 1.0e6                     # an order or infusion still running when added: its end lies far beyond any stay
ROUTES = [("Oral", "PO"), ("IV", "IV"), ("Subcutaneous", "SC"), ("Intramuscular", "IM"), ("By tube", "NG"), ("Rectal", "PR"),
          ("Topical", "TP"), ("Eye drops", "OU"), ("Inhaled", "IH"), ("Nasal", "NU")]
UNITS = ["Medical Intensive Care Unit (MICU)", "Surgical Intensive Care Unit (SICU)", "Cardiac Vascular Intensive Care Unit (CVICU)",
         "Coronary Care Unit (CCU)", "Trauma SICU (TSICU)", "Neuro Intermediate"]
LOCAL_WORD = {"TP": "topical", "OU": "eye", "OD": "eye", "OS": "eye", "IH": "inhaled", "NU": "nasal", "VG": "vaginal",
              "AU": "ear", "AD": "ear", "AS": "ear", "NEB": "inhaled", "TD": "skin patch", "IN": "nasal"}
ROUTE_WORD = {"PO": "oral", "ORAL": "oral", "IV": "IV", "IV DRIP": "IV infusion", "IV BOLUS": "IV", "SC": "subcutaneous",
              "SUBCUT": "subcutaneous", "IM": "intramuscular", "NG": "by tube", "PO/NG": "oral / tube", "PR": "rectal", "SL": "sublingual"}

# ----------------------------------------------------------------------------- one stay


def nice(name):
    s = (name or "").strip()
    return s[:1].upper() + s[1:] if s else s


def route_word(route, tok):
    r = (route or "").strip().upper()
    if tok.endswith("_local"):
        return LOCAL_WORD.get(r, "local")
    return ROUTE_WORD.get(r, r.lower() if r else "")


class Stay:
    """One exported stay: model input tokens per moment, and the order record's state per moment."""

    def __init__(self, p, med_vocab, icu_vocab, edges):
        self.p = p
        orders = [(s * H, None if e is None else e * H, tok, w, i) for s, e, tok, w, i, _, _ in p["med"]["orders"]]
        self.orders = orders
        self.names = {}
        for (s, e, tok, w, i, name, route) in p["med"]["orders"]:
            self.names.setdefault(tok, (nice(name), route_word(route, tok)))
        disch = p["med"]["disch_h"] * H
        groups = B.med_events(0.0, disch, orders)
        if MUTANT == "starts_before_stops":
            groups = [(t, sorted(ev, key=lambda z: z[0] != "+")) for t, ev in groups]
        self.med = self._med_tokens(groups, med_vocab)
        self.icu = None
        if p.get("icu"):
            rows = [(s * H, e * H, d, rate, lk) for s, e, d, rate, lk, _, _ in p["icu"]["rows"]]
            self.icu_label = {}
            for _, _, d, _, _, label, unit in p["icu"]["rows"]:
                self.icu_label.setdefault(d, (nice(label), unit))
            self.icu = self._icu_tokens(p["icu"]["in_h"] * H, rows, edges, icu_vocab)
        times = set(self.med["times"]) | (set(self.icu["times"]) if self.icu else set())
        self.moments = sorted(times)
        self.timeline = self._timeline()

    def _med_tokens(self, groups, vocab):
        toks, ends, times, states = [], [], [], []
        cnt, ever, stopped_at, started_at, restarted = collections.Counter(), [], {}, {}, set()
        w = i = 0
        prev = 0.0 if MUTANT != "gap_from_first_event" else (groups[0][0] if groups else 0.0)
        events = []
        for t, evs in groups:
            gt = B.gap_token(t - prev)
            if gt:
                toks.append(gt)
            prev = t
            for kind, k in evs:
                _, _, tok, is_w, is_i = self.orders[k]
                if kind == "+":
                    if tok in stopped_at and cnt[tok] == 0:
                        restarted.add(tok)
                    cnt[tok] += 1
                    started_at.setdefault(tok, t)
                    if tok not in ever:
                        ever.append(tok)
                else:
                    cnt[tok] -= 1
                    if cnt[tok] == 0:
                        stopped_at[tok] = t
                w += (1 if kind == "+" else -1) * is_w
                i += (1 if kind == "+" else -1) * is_i
                toks += [kind, tok if tok in vocab else "drug_other"]
                events.append((t, kind, tok))
            ends.append(len(toks))
            times.append(t)
            states.append({"count": dict(cnt), "ever": list(ever), "alert": w > 0 and i > 0, "warfarin_given": any(o[3] for o in self.orders if o[0] <= t),
                           "stopped_at": dict(stopped_at), "restarted": set(restarted)})
        return {"tokens": toks, "ends": ends, "times": times, "states": states, "events": events}

    def _icu_tokens(self, intime, rows, edges, vocab):
        groups = B.icu_events(rows, edges)
        rate_at = self._icu_rates(rows)
        far = OPEN_H * H / 2                 # the end of an infusion still running: not part of the stay
        keep = [j for j, (t, _) in enumerate(groups) if t < far]
        groups, rate_at = [groups[j] for j in keep], [rate_at[j] for j in keep]
        toks, ends, times, states, events = [], [], [], [], []
        cur, rate, changed = {}, {}, {}
        prev = intime
        for (t, pairs), (_, rpairs) in zip(groups, rate_at):
            gt = B.gap_token(t - prev)
            if gt:
                toks.append(gt)
            prev = t
            for (d, v), (_, r) in zip(pairs, rpairs):
                before = cur.get(d)
                cur[d] = v
                rate[d] = r
                if before != v:
                    changed[d] = t
                toks += [d if d in vocab else "drip_other", v]
                events.append((t, d, before, v, r))
            ends.append(len(toks))
            times.append(t)
            states.append({"value": dict(cur), "rate": dict(rate), "changed": dict(changed)})
        return {"tokens": toks, "ends": ends, "times": times, "states": states, "events": events}

    @staticmethod
    def _icu_rates(rows):
        """The same walk as B.icu_events, keeping the running rate instead of its band (for display)."""
        starts, ends = collections.defaultdict(list), collections.defaultdict(list)
        for r in rows:
            starts[r[0]].append(r)
            ends[r[1]].append(r)
        continuing = {(r[4], r[0]) for r in rows}
        active = collections.defaultdict(dict)
        out = []
        for t in sorted(set(starts) | set(ends)):
            touched = []
            for s, e, d, rate, link in ends.get(t, []):
                if (link, t) in continuing:
                    continue
                active[d].pop(link, None)
                touched.append(d)
            for s, e, d, rate, link in starts.get(t, []):
                active[d][link] = (rate, t)
                touched.append(d)
            out.append((t, [(d, max(active[d].values(), key=lambda z: z[1])[0] if active[d] else None) for d in dict.fromkeys(touched)]))
        return out

    def upto(self, part, t):
        """Index of the last group at or before t (-1 if none)."""
        if not part:
            return -1
        g = -1
        for j, tt in enumerate(part["times"]):
            if tt <= t:
                g = j
            else:
                break
        return g

    def _timeline(self):
        out = []
        for t, kind, tok in self.med["events"]:
            name, route = self.names.get(tok, (tok, ""))
            out.append({"h": t / H, "area": "med", "kind": "start" if kind == "+" else "stop", "tok": tok,
                        "interaction": (B.has(tok, B.WARFARIN) or B.has(tok, B.INTERACT)) and not tok.endswith("_local"),
                        "text": f"{name}{' (' + route + ')' if route else ''} {'ordered' if kind == '+' else 'stopped'}"})
        if self.icu:
            for t, d, before, v, r in self.icu["events"]:
                name, unit = self.icu_label.get(d, (d, ""))
                dose = f"{r:.3g} {unit}" if r is not None else ""
                if v == "OFF":
                    txt, kind = f"{name} infusion stopped", "stop"
                elif before in (None, "OFF"):
                    txt, kind = f"{name} infusion started at {dose}", "start"
                else:
                    txt, kind = f"{name} infusion adjusted to {dose}", "change"
                out.append({"h": t / H, "area": "icu", "kind": kind, "text": txt, "tok": d})
        out.sort(key=lambda e: (e["h"], e["area"] != "med", e["kind"] != "stop"))
        marks = {(round(h, 3), tok, area) for h, tok, area in self.p.get("_marks", [])}
        for e in out:
            if (round(e["h"], 3), e["tok"], e["area"]) in marks:
                e["added"] = True
        mi = {t: j for j, t in enumerate(self.moments)}
        for e in out:
            e["m"] = mi[round_key(self.moments, e["h"] * H)]
        return out


def round_key(moments, t):
    best = min(moments, key=lambda m: abs(m - t))
    return best

# ----------------------------------------------------------------------------- models


def pick_run(sweep, setting, task, model="dp21"):
    """The run of `model` whose late validation score is the median (lower middle for an even count)."""
    rs = [(ST.late(r["curve"], task), k) for k, r in sweep["runs"].items()
          if r["setting"] == setting and r["model"] == model and not r.get("diverged") and not r.get("oom")]
    rs = sorted((s, k) for s, k in rs if s is not None)
    if not rs:
        raise SystemExit(f"no finished {model} run for {setting} in the sweep results")
    return rs[(len(rs) - 1) // 2][1]


class Model:
    def __init__(self, path, device):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.vocab, self.name = ck["vocab"], ck["name"]
        self.net = ST.build_model(ck["name"], len(self.vocab), ck["d_ff"], ck["dims"]).to(device).eval()
        self.net.load_state_dict(ck["state_dict"])
        self.device = device
        self.aid = ST.answer_ids(self.vocab)

    def ask(self, prefix, queries, task):
        """prefix: tokens; queries: list of token lists. -> list of {answer: probability}."""
        ids = [self.vocab.get(t, 1) for t in prefix]
        seqs = [ids + [self.vocab.get(t, 1) for t in q_] for q_ in queries]
        answers = ST.ANSWERS[task]
        aid = self.aid[ST.TCODE[task]].to(self.device)
        out = [None] * len(seqs)
        order = sorted(range(len(seqs)), key=lambda j: len(seqs[j]))
        with torch.no_grad():
            for idxs in ST.batches_by_budget([len(seqs[j]) for j in order], ST.BUDGET):
                js = [order[j] for j in idxs]
                T = max(len(seqs[j]) for j in js)
                x = torch.zeros(len(js), T, dtype=torch.long)
                for b, j in enumerate(js):
                    x[b, :len(seqs[j])] = torch.tensor(seqs[j])
                pos = torch.tensor([len(seqs[j]) - 1 - (1 if MUTANT == "read_before_query" else 0) for j in js])
                h = ST.hidden(self.net, x.to(self.device))[torch.arange(len(js)), pos.to(self.device)]
                pr = torch.softmax(self.net.head(h)[:, aid], -1).cpu().tolist()
                for b, j in enumerate(js):
                    out[j] = dict(zip(answers, pr[b]))
        return out

# ----------------------------------------------------------------------------- the service


class EditError(ValueError):
    pass


class Service:
    """Each stay is its original record plus the list of actions added on this screen (new orders, stops, infusion
    changes), replayed in order. Patients created here have an empty original record. The actions are kept in
    added.json next to the patients file (outside the repository)."""

    def __init__(self, patients_path, med_path, icu_path, edges, device="cpu", sweep=None, build=None, added_path=None):
        self.base = {p["id"]: p for p in json.load(open(patients_path))["patients"]}
        self.order = list(self.base)
        self.med = Model(med_path, device)
        self.icu = Model(icu_path, device) if icu_path else None
        self.edges = edges
        self.dvocab = self.icu.vocab if self.icu else {}
        self.units = {}
        self.cache, self.lock, self.times_ms = {}, threading.RLock(), collections.deque(maxlen=200)
        self.sweep, self.build = sweep, build
        self.added_path = added_path or os.path.join(os.path.dirname(os.path.abspath(patients_path)), "added.json")
        self.actions = collections.defaultdict(list)
        if os.path.exists(self.added_path) and MUTANT != "no_persist":
            saved = json.load(open(self.added_path))
            for pid, p in saved.get("new", {}).items():
                self.base[pid] = p
                self.order.append(pid)
            for pid, acts in saved.get("actions", {}).items():
                if pid in self.base:
                    self.actions[pid] = acts
        self.data, self.stays = [], {}
        for pid in self.order:
            self._rebuild(pid)
        self.names = {}
        for s in self.stays.values():
            self.names.update({k: v[0] for k, v in s.names.items()})

    # ---- editing
    def _rebuild(self, pid):
        p = copy.deepcopy(self.base[pid])
        p["_marks"] = []
        for a in self.actions.get(pid, []):
            self._apply(p, a)
        self.data = [q for q in self.data if q["id"] != pid]
        self.data.append(p)
        self.data.sort(key=lambda q: self.order.index(q["id"]))
        self.stays[pid] = Stay(p, self.med.vocab, self.dvocab, self.edges)
        for k in [k for k in self.cache if k[0] == pid]:
            del self.cache[k]

    def _apply(self, p, a):
        h = float(a["h"])
        created = p.get("created", False)
        if h < 0:
            raise EditError("time is before admission")
        if not created and h > p["los_h"] + 1e-9:
            raise EditError("time is after discharge")
        if a["type"] == "order":
            local = not B.systemic(a["route"])
            tok = a["tok"] + ("_local" if local else "")
            if tok not in self.med.vocab:
                raise EditError("this medicine is not in MedState's list" + (" for that route" if local else ""))
            p["med"]["orders"].append([h, None, tok, B.has(tok, B.WARFARIN) and not local, B.has(tok, B.INTERACT) and not local,
                                       a.get("name") or nice(a["tok"].replace("_", " ")), a["route"]])
            p["_marks"].append([h, tok, "med"])
        elif a["type"] == "stop":
            tok = a["tok"]
            active = [o for o in p["med"]["orders"] if o[2] == tok and o[0] < h and (o[1] is None or o[1] > h)]
            if not active:
                raise EditError("this medicine is not being given at that time")
            for o in (active if a.get("scope") == "all" and MUTANT != "stop_one_when_all" else [max(active, key=lambda o: o[0])]):
                o[1] = h
            p["_marks"].append([h, tok, "med"])
        elif a["type"] == "infusion":
            if not p.get("icu"):
                raise EditError("this patient is not in the ICU")
            d, rate = a["tok"], a.get("rate")
            if d not in self.edges or d not in self.dvocab:
                raise EditError("this infusion is not in MedState's list")
            if h < p["icu"]["in_h"]:
                raise EditError("time is before ICU admission")
            rows = p["icu"]["rows"]
            active = [r for r in rows if r[2] == d and r[0] <= h < r[1]]
            if rate is None and not active:
                raise EditError("this infusion is not running at that time")
            link = active[0][4] if active else (max((r[4] for r in rows), default=-1) + 1)
            for r in active:
                r[1] = h
            rows[:] = [r for r in rows if r[1] > r[0]]
            if rate is not None:
                if float(rate) <= 0:
                    raise EditError("the rate must be above zero")
                label = next((r[5] for r in rows if r[2] == d), None) or nice(d.replace("_", " "))
                rows.append([h, OPEN_H, d, float(rate), link, label, a.get("unit") or ""])
            p["_marks"].append([h, d, "icu"])
        else:
            raise EditError("unknown action")
        if created:
            p["los_h"] = max(p["los_h"], h)

    def _save(self):
        new = {pid: self.base[pid] for pid in self.order if self.base[pid].get("created")}
        with open(self.added_path + ".tmp", "w") as f:
            json.dump({"new": new, "actions": {k: v for k, v in self.actions.items() if v}}, f)
        os.replace(self.added_path + ".tmp", self.added_path)

    def add(self, pid, a):
        with self.lock:
            if pid not in self.base:
                raise EditError("no such patient")
            a = {k: a[k] for k in ("type", "tok", "route", "h", "scope", "rate", "unit", "name") if k in a}
            self.actions[pid].append(a)
            try:
                self._rebuild(pid)
            except EditError:
                self.actions[pid].pop()
                self._rebuild(pid)
                raise
            self._save()
            s = self.stays[pid]
            t = float(a["h"]) * H
            m = min(range(len(s.moments)), key=lambda j: abs(s.moments[j] - t)) if s.moments else 0
            return {"ok": True, "m": m}

    def undo(self, pid):
        with self.lock:
            if self.actions.get(pid) and MUTANT != "undo_noop":
                self.actions[pid].pop()
            self._rebuild(pid)
            self._save()
            return {"ok": True, "left": len(self.actions.get(pid, []))}

    def reset(self, pid):
        with self.lock:
            self.actions[pid] = []
            self._rebuild(pid)
            self._save()
            return {"ok": True}

    def new_patient(self, info):
        with self.lock:
            n = 1 + sum(1 for q in self.order if q.startswith("N"))
            pid = f"N{n:02d}"
            while pid in self.base:
                n += 1
                pid = f"N{n:02d}"
            sex = info.get("sex") if info.get("sex") in ("F", "M") else None
            age = int(info["age"]) if str(info.get("age", "")).isdigit() and 0 < int(info["age"]) < 120 else None
            clock = float(info.get("admit_clock_h", 8.0)) % 24
            bed = max((q.get("bed", 0) for q in self.base.values()), default=0) + 1
            p = {"id": pid, "bed": bed, "age": age, "sex": sex, "admission": info.get("admission") or "Emergency", "admit_clock_h": clock,
                 "los_h": 0.0, "flags": {}, "created": True, "med": {"disch_h": OPEN_H, "orders": []},
                 "icu": {"in_h": 0.0, "out_h": None, "unit": info.get("unit") or UNITS[0], "rows": []} if info.get("icu") else None}
            self.base[pid] = p
            self.order.append(pid)
            self._rebuild(pid)
            self._save()
            return {"ok": True, "id": pid}

    def delete(self, pid):
        with self.lock:
            if not self.base.get(pid, {}).get("created"):
                raise EditError("only patients created here can be removed")
            del self.base[pid]
            self.order.remove(pid)
            self.actions.pop(pid, None)
            self.data = [q for q in self.data if q["id"] != pid]
            self.stays.pop(pid, None)
            self._save()
            return {"ok": True}

    def catalog(self):
        meds = sorted({t[:-len("_local")] if t.endswith("_local") else t for t in self.med.vocab
                       if t not in ST.SPECIALS and t not in B.VALUES and not t.startswith("DT")} - {"drug_other", "drip_other"})
        out = [{"tok": t, "name": self.names.get(t) or nice(t.replace("_", " "))} for t in meds]
        out.sort(key=lambda x: x["name"].lower())
        bands = []
        for d in sorted(self.edges):
            if d in self.dvocab:
                unit = next((r[6] for p in self.data if p.get("icu") for r in p["icu"]["rows"] if r[2] == d), None)
                bands.append({"tok": d, "name": nice(d.replace("_", " ")), "unit": unit or self.units.get(d, ""),
                              "edges": self.edges[d]})
        return {"medicines": out, "routes": [{"label": l, "code": c} for l, c in ROUTES], "infusions": bands, "units": UNITS}

    def patients(self):
        out = []
        for p in self.data:
            s = self.stays[p["id"]]
            out.append({"id": p["id"], "bed": p["bed"], "age": p["age"], "sex": p["sex"], "admission": p["admission"],
                        "icu": bool(p.get("icu")), "unit": (p.get("icu") or {}).get("unit"), "los_h": p["los_h"],
                        "warfarin": any(o[3] for o in s.orders), "moments": len(s.moments), "created": bool(p.get("created")),
                        "edits": len(self.actions.get(p["id"], []))})
        return out

    def patient(self, pid):
        p, s = next(q for q in self.data if q["id"] == pid), self.stays[pid]
        return {"id": pid, "bed": p["bed"], "age": p["age"], "sex": p["sex"], "admission": p["admission"], "admit_clock_h": p["admit_clock_h"],
                "los_h": p["los_h"], "created": bool(p.get("created")), "edits": len(self.actions.get(pid, [])), "icu": p.get("icu") and {"in_h": p["icu"]["in_h"], "out_h": p["icu"]["out_h"], "unit": p["icu"]["unit"]},
                "moments": [t / H for t in s.moments], "timeline": s.timeline}

    def state(self, pid, m):
        key = (pid, m)
        with self.lock:
            if key in self.cache:
                return self.cache[key]
            t0 = time.time()
            s = self.stays[pid]
            if not s.moments:
                return {"m": 0, "h": 0.0, "meds": [], "alert": None, "infusions": [], "ms": 0.0}
            m = max(0, min(m, len(s.moments) - 1))
            t = s.moments[m]
            res = {"m": m, "h": t / H, "meds": [], "alert": None, "infusions": []}
            g = s.upto(s.med, t)
            if g >= 0:
                st = s.med["states"][g]
                prefix = s.med["tokens"][:s.med["ends"][g]]
                drugs = st["ever"]
                assessed = [d for d in drugs if d in self.med.vocab]
                ans = self.med.ask(prefix, [["?", d] for d in assessed], "T1")
                pm = dict(zip(assessed, ans))
                for d in drugs:
                    name, route = s.names.get(d, (d, ""))
                    rec_on = st["count"].get(d, 0) > 0
                    item = {"token": d, "name": name, "route": route, "record_on": rec_on, "record_orders": st["count"].get(d, 0),
                            "warfarin": B.has(d, B.WARFARIN) and not d.endswith("_local"),
                            "interacting": B.has(d, B.INTERACT) and not d.endswith("_local"),
                            "stopped_h": st["stopped_at"][d] / H if d in st["stopped_at"] else None,
                            "restarted": d in st["restarted"], "assessed": d in pm}
                    if d in pm:
                        item["on"] = pm[d]["YES"] >= 0.5
                        item["certainty"] = max(pm[d]["YES"], pm[d]["NO"])
                    res["meds"].append(item)
                if st["warfarin_given"]:
                    a = self.med.ask(prefix, [["?ALERT"]], "T2")[0]
                    on = a["YES"] >= 0.5
                    partners = [it["name"] for it in res["meds"] if it.get("on") and B.has(it["token"], B.INTERACT) and not it["token"].endswith("_local")]
                    wf = [it["name"] for it in res["meds"] if it.get("on") and B.has(it["token"], B.WARFARIN) and not it["token"].endswith("_local")]
                    res["alert"] = {"on": on, "certainty": max(a["YES"], a["NO"]), "record_on": st["alert"], "warfarin": wf, "partners": partners}
            if s.icu and self.icu:
                gi = s.upto(s.icu, t)
                if gi >= 0:
                    st = s.icu["states"][gi]
                    prefix = s.icu["tokens"][:s.icu["ends"][gi]]
                    drips = [d for d in st["value"]]
                    assessed = [d for d in drips if d in self.icu.vocab]
                    ans = self.icu.ask(prefix, [["?", d] for d in assessed], "T3")
                    pm = dict(zip(assessed, ans))
                    for d in drips:
                        name, unit = s.icu_label.get(d, (d, ""))
                        rec = st["value"][d]
                        item = {"token": d, "name": name, "unit": unit, "record_level": LEVEL[rec], "record_rate": st["rate"].get(d),
                                "changed_h": st["changed"].get(d, 0) / H, "assessed": d in pm, "range": self.range_text(d, unit)}
                        if d in pm:
                            best = max(pm[d], key=pm[d].get)
                            item.update(level=LEVEL[best], level_code=best, certainty=pm[d][best],
                                        range_now=self.range_text(d, unit, best))
                        res["infusions"].append(item)
            res["ms"] = round((time.time() - t0) * 1000, 1)
            self.times_ms.append(res["ms"])
            self.cache[key] = res
            return res

    def range_text(self, d, unit, code=None):
        e = self.edges.get(d)
        if not e:
            return ""
        if code is None:
            return f"levels: low < {e[0]:.3g}, moderate < {e[1]:.3g}, high < {e[2]:.3g} {unit}"
        lo_hi = {"B1": f"below {e[0]:.3g}", "B2": f"{e[0]:.3g} to {e[1]:.3g}", "B3": f"{e[1]:.3g} to {e[2]:.3g}", "B4": f"above {e[2]:.3g}", "OFF": ""}
        return f"{lo_hi[code]} {unit}".strip() if lo_hi[code] else ""

    def reliability(self):
        """Validation results of the two models in use, in plain words (from the sweep's own final scores)."""
        out = {"items": [], "speed_ms": round(statistics.median(self.times_ms), 1) if self.times_ms else None}
        if not self.sweep:
            return out
        runs = self.sweep["runs"]
        med = runs.get(self.med_key, {}).get("final", {})
        icu = runs.get(self.icu_key, {}).get("final", {}) if self.icu_key else {}
        n_med = n_icu = None
        if self.build:
            n_med = self.build["splits"]["dev"].get("med_streams")
            n_icu = self.build["splits"]["dev"].get("icu_streams")
        pct = lambda x: None if x is None else round(100 * x, 1)      # noqa: E731
        if "T1" in med:
            t1 = med["T1"]
            act, stp = t1["per_kind"]["ACTIVE"], t1["per_kind"]["STOPPED"]
            restarted = 2 * t1["primary"] - stp if t1.get("primary") is not None else None
            out["items"] += [{"area": "Medicines", "what": "Medicines still being given, shown as active", "pct": pct(act)},
                             {"area": "Medicines", "what": "Medicines that were stopped, shown as stopped", "pct": pct(stp)},
                             {"area": "Medicines", "what": "Medicines stopped earlier and given again, shown correctly", "pct": pct(restarted)}]
        if "T2" in med:
            t2 = med["T2"]["per_kind"]
            out["items"] += [{"area": "Warfarin interaction alert", "what": "Warfarin interaction present, alert shown", "pct": pct(t2.get("ON"))},
                             {"area": "Warfarin interaction alert", "what": "Interaction over, alert cleared", "pct": pct(t2.get("ENDED"))}]
        if "T3" in icu:
            t3 = icu["T3"]
            out["items"] += [{"area": "ICU infusions", "what": "Running infusions, dose level correct", "pct": pct(t3["per_kind"].get("ON"))},
                             {"area": "ICU infusions", "what": "Stopped infusions, shown as off", "pct": pct(t3["per_kind"].get("OFF_AFTER"))},
                             {"area": "ICU infusions", "what": "Asked long after the last change", "pct": pct(t3.get("primary"))}]
        out["checked"] = {"admissions": n_med, "icu_stays": n_icu}
        out["limitations"] = []
        if med.get("T1", {}).get("counting"):
            out["limitations"].append({"what": "Two orders of the same medicine overlap and one of them is stopped: the medicine is "
                                               "still being given, but this is shown correctly less often",
                                       "pct": pct(med["T1"]["counting"][0])})
        return out

# ----------------------------------------------------------------------------- web server (this computer only)


def make_handler(svc):
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, code, body, ctype="application/json"):
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            u = urllib.parse.urlparse(self.path)
            q_ = urllib.parse.parse_qs(u.query)
            try:
                if u.path in ("/", "/index.html"):
                    return self.send(200, open(UI, "rb").read(), "text/html; charset=utf-8")
                if u.path.startswith("/static/"):
                    name = u.path[len("/static/"):]
                    ext = os.path.splitext(name)[1]
                    path = os.path.join(STATIC, name)
                    if "/" in name or "\\" in name or ".." in name or ext not in STATIC_TYPES or not os.path.isfile(path):
                        return self.send(404, {"error": "not found"})
                    return self.send(200, open(path, "rb").read(), STATIC_TYPES[ext])
                if u.path == "/api/patients":
                    return self.send(200, svc.patients())
                if u.path == "/api/patient":
                    return self.send(200, svc.patient(q_["id"][0]))
                if u.path == "/api/state":
                    return self.send(200, svc.state(q_["id"][0], int(q_["m"][0])))
                if u.path == "/api/reliability":
                    return self.send(200, svc.reliability())
                if u.path == "/api/catalog":
                    return self.send(200, svc.catalog())
                return self.send(404, {"error": "not found"})
            except EditError as e:
                return self.send(400, {"error": str(e)})
            except (KeyError, StopIteration, ValueError) as e:
                return self.send(400, {"error": type(e).__name__})

        def do_POST(self):
            u = urllib.parse.urlparse(self.path)
            try:
                n = int(self.headers.get("Content-Length") or 0)
                if n > 20000:
                    return self.send(413, {"error": "too large"})
                body = json.loads(self.rfile.read(n) or b"{}")
                if u.path == "/api/event":
                    return self.send(200, svc.add(body["id"], body))
                if u.path == "/api/undo":
                    return self.send(200, svc.undo(body["id"]))
                if u.path == "/api/reset":
                    return self.send(200, svc.reset(body["id"]))
                if u.path == "/api/patient/new":
                    return self.send(200, svc.new_patient(body))
                if u.path == "/api/patient/delete":
                    return self.send(200, svc.delete(body["id"]))
                return self.send(404, {"error": "not found"})
            except EditError as e:
                return self.send(400, {"error": str(e)})
            except (KeyError, ValueError, TypeError, json.JSONDecodeError) as e:
                return self.send(400, {"error": f"bad request ({type(e).__name__})"})
    return Handler


def serve(svc, host=HOST, port=PORT):
    if MUTANT != "bind_all":
        assert host in ("127.0.0.1", "localhost"), "this tool serves this computer only"
    srv = http.server.ThreadingHTTPServer((host if MUTANT != "bind_all" else "0.0.0.0", port), make_handler(svc))
    return srv

# ----------------------------------------------------------------------------- self-test (synthetic stays only)


def _toy_assets(d, n=6):
    """Synthetic stays in the export's format, a tiny vocabulary and two tiny trained checkpoints."""
    import state_bench_floors as SF
    rng = random.Random(3)
    names = ["warfarin", "fluconazole", "metronidazole_local", "amiodarone", "drug_a", "drug_b", "drug_c"]
    drips = ["nore", "prop", "fent", "vaso", "insu", "hepa"]
    edges = {dd: [1.0, 2.0, 3.0] for dd in drips}
    pats = []
    for j in range(n):
        disch, orders, _ = SF._synthetic_med(rng)
        rows, _, _ = SF._synthetic_icu(rng)
        rows = [r for r in rows if r[2] in drips]
        pats.append({"id": f"P{j + 1:02d}", "bed": j + 1, "age": 60 + j, "sex": "F" if j % 2 else "M", "admission": "Emergency",
                     "admit_clock_h": 13.25, "los_h": disch / H, "flags": {},
                     "med": {"disch_h": disch / H, "orders": [[s / H, None if e is None else e / H, tok, w, i, tok.replace("_", " "), "PO" if not tok.endswith("_local") else "TP"]
                                                             for s, e, tok, w, i in orders]},
                     "icu": {"in_h": 1.0, "out_h": 90.0, "unit": "Medical Intensive Care Unit (MICU)",
                             "rows": [[s + 1.0, e + 1.0, dd, rate, lk, dd.title(), "mcg/kg/min"] for s, e, dd, rate, lk in rows]}})
    # one stay with a dose change: an order stopped and a new one started at the same moment, and a restart
    pats[0]["med"]["orders"] += [[400.0, 410.0, "drug_c", False, False, "drug c", "PO"], [410.0, 430.0, "drug_c", False, False, "drug c", "PO"],
                                 [440.0, None, "drug_c", False, False, "drug c", "PO"]]
    pats[0]["med"]["disch_h"] = 500.0
    pp = os.path.join(d, "patients.json")
    json.dump({"patients": pats}, open(pp, "w"))
    med_vocab = {t: k for k, t in enumerate(dict.fromkeys(ST.SPECIALS + [g for _, g in B.GAPS] + ["DT5"] + list(B.VALUES) + names))}
    icu_vocab = {t: k for k, t in enumerate(dict.fromkeys(ST.SPECIALS + [g for _, g in B.GAPS] + ["DT5"] + list(B.VALUES) + drips))}
    paths = []
    for name, vocab in (("med", med_vocab), ("icu", icu_vocab)):
        torch.manual_seed(0)
        net = ST.build_model("dp21", len(vocab), 40, ST.TOY)
        path = os.path.join(d, f"{name}_dp21_run0.pt")
        torch.save({"state_dict": net.state_dict(), "name": "dp21", "setting": name, "d_ff": 40, "dims": ST.TOY, "vocab": vocab,
                    "layer_orders": [2, 1]}, path)
        paths.append(path)
    return pp, paths[0], paths[1], edges


def _checks():
    c = []
    with tempfile.TemporaryDirectory() as d:
        pp, medp, icup, edges = _toy_assets(d)
        svc = Service(pp, medp, icup, edges)
        svc.med_key = svc.icu_key = None
        # 1. the model input equals the benchmark's stream with its questions removed
        same, n = True, 0
        for p in svc.data:
            s = svc.stays[p["id"]]
            orders = s.orders
            vocab = {"drugs": list(svc.med.vocab), "index": set(svc.med.vocab)}
            ref, _ = B.med_stream(0.0, p["med"]["disch_h"] * H, orders, vocab, random.Random(0), 0, False, collections.Counter())
            same &= ref == s.med["tokens"]
            rows = [(r[0] * H, r[1] * H, r[2], r[3], r[4]) for r in p["icu"]["rows"]]
            iv = {"drips": list(svc.icu.vocab), "dindex": set(svc.icu.vocab)}
            iref, _ = B.icu_stream(p["icu"]["in_h"] * H, rows, edges, iv, random.Random(0), 0, collections.Counter())
            same &= iref == s.icu["tokens"]
            n += 1
        c.append((f"the model reads exactly the benchmark's stream for each stay ({n} medication and {n} ICU streams)", same))
        # 2. the order record's state at every moment agrees with an independent replay of the orders
        ok = True
        for p in svc.data:
            s = svc.stays[p["id"]]
            disch = p["med"]["disch_h"] * H
            for g, t in enumerate(s.med["times"]):
                act, alert = B._replay_med(0.0, disch, s.orders, t)
                st = s.med["states"][g]
                ok &= {k for k, v in st["count"].items() if v > 0} == act and st["alert"] == alert
        c.append(("the record's medicines and alert at every moment equal an independent replay of the orders", ok))
        # 3. displayed infusion doses agree with their dose levels
        ok = True
        for p in svc.data:
            s = svc.stays[p["id"]]
            for t, d_, before, v, r in s.icu["events"]:
                ok &= (v == "OFF") == (r is None) and (r is None or B.band(edges[d_], r) == v)
        c.append(("each displayed infusion rate lies in the dose level the model is taught for it", ok))
        # 4. answers asked in a batch equal answers asked one at a time, at the query token
        p0 = svc.data[0]
        s0 = svc.stays[p0["id"]]
        g = len(s0.med["times"]) - 1
        prefix = s0.med["tokens"][:s0.med["ends"][g]]
        drugs = [d_ for d_ in s0.med["states"][g]["ever"] if d_ in svc.med.vocab]
        batch = svc.med.ask(prefix, [["?", d_] for d_ in drugs], "T1")
        ok = True
        for d_, b in zip(drugs, batch):
            ids = torch.tensor([[svc.med.vocab[t] for t in prefix + ["?", d_]]])
            with torch.no_grad():
                h = ST.hidden(svc.med.net, ids)[0, -1]
                pr = torch.softmax(svc.med.net.head(h)[svc.med.aid[0]], -1).tolist()
            ok &= abs(pr[0] - b["YES"]) < 1e-5
        c.append((f"answers asked together equal answers asked alone, read at the question ({len(drugs)} medicines)", ok and len(drugs) > 0))
        # 5. the web service: this computer only; every screen's data; no identifiers in what it serves
        srv = serve(svc, HOST, 0)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            get = lambda path: json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=30).read())  # noqa: E731
            pts = get("/api/patients")
            pat = get(f"/api/patient?id={pts[0]['id']}")
            st = get(f"/api/state?id={pts[0]['id']}&m={len(pat['moments']) - 1}")
            rel = get("/api/reliability")
            bound = srv.server_address[0]
            codes = []
            for path_ in ("/static/../clinic_app.py", "/static/..%2Fclinic_app.py", "/static/clinic_app.py", "/static/x.woff2"):
                try:
                    urllib.request.urlopen(f"http://127.0.0.1:{port}{path_}", timeout=10)
                    codes.append(200)
                except urllib.error.HTTPError as e:
                    codes.append(e.code)
            font = urllib.request.urlopen(f"http://127.0.0.1:{port}/static/plus-jakarta-sans-latin-700-normal.woff2", timeout=10)
            fok = font.status == 200 and font.headers.get("Content-Type") == "font/woff2" and len(font.read()) > 5000
            c.append((f"the font is served from this computer, and nothing outside its folder can be fetched ({codes})",
                      fok and all(cd == 404 for cd in codes)))
            keys_ok = set(st) >= {"meds", "alert", "infusions", "ms"} and all("on" in m_ or not m_["assessed"] for m_ in st["meds"])
            c.append((f"local service answers every screen (bound to {bound}; {len(pts)} stays; {len(pat['timeline'])} timeline events; "
                      f"{len(st['meds'])} medicines and {len(st['infusions'])} infusions at the last moment)",
                      bound == "127.0.0.1" and keys_ok and len(pat["timeline"]) > 0 and "items" in rel))
        finally:
            srv.shutdown()
            srv.server_close()
        # 7. editing: a patient built event by event, a recorded stay extended, undo, saved and reloaded
        nid = svc.new_patient({"age": "70", "sex": "F", "admission": "Emergency", "icu": True, "unit": UNITS[0], "admit_clock_h": 8})["id"]

        def tryadd(pid, a):
            try:
                svc.add(pid, a)
                return None
            except EditError as e:
                return str(e)
        steps = [{"type": "order", "tok": "warfarin", "route": "PO", "h": 1.0}, {"type": "order", "tok": "fluconazole", "route": "PO", "h": 5.0},
                 {"type": "order", "tok": "drug_a", "route": "PO", "h": 6.0}, {"type": "order", "tok": "drug_a", "route": "PO", "h": 8.0},
                 {"type": "stop", "tok": "drug_a", "h": 9.0, "scope": "all"}, {"type": "stop", "tok": "fluconazole", "h": 50.0, "scope": "one"},
                 {"type": "infusion", "tok": "nore", "rate": 1.5, "h": 2.0, "unit": "mcg/kg/min"}, {"type": "infusion", "tok": "nore", "rate": 2.5, "h": 10.0},
                 {"type": "infusion", "tok": "prop", "rate": 0.5, "h": 3.0}, {"type": "infusion", "tok": "nore", "rate": None, "h": 20.0},
                 {"type": "order", "tok": "metronidazole", "route": "TP", "h": 12.0}]
        errs = [e for e in (tryadd(nid, a) for a in steps) if e]
        p = next(q for q in svc.data if q["id"] == nid)
        s = svc.stays[nid]
        vocab = {"drugs": list(svc.med.vocab), "index": set(svc.med.vocab)}
        orders = [(o[0] * H, None if o[1] is None else o[1] * H, o[2], o[3], o[4]) for o in p["med"]["orders"]]
        ref, _ = B.med_stream(0.0, OPEN_H * H, orders, vocab, random.Random(0), 0, False, collections.Counter())
        rows = [(r[0] * H, r[1] * H, r[2], r[3], r[4]) for r in p["icu"]["rows"]]
        iv = {"drips": list(svc.icu.vocab), "dindex": set(svc.icu.vocab)}
        iref, _ = B.icu_stream(0.0, rows, edges, iv, random.Random(0), 0, collections.Counter())
        tail = iref[len(s.icu["tokens"]):]
        stream_ok = ref == s.med["tokens"] and iref[:len(s.icu["tokens"])] == s.icu["tokens"] and tail[-2:] == ["prop", "OFF"] and len(tail) <= 3

        def rec(h):
            return s.med["states"][s.upto(s.med, h * H)]
        record_ok = rec(5.0)["alert"] and not rec(50.0)["alert"] and rec(9.0)["count"].get("drug_a", 0) == 0 \
            and "metronidazole_local" in rec(12.0)["count"] \
            and [o[4] for o in p["med"]["orders"] if o[2] == "metronidazole_local"] == [False]
        bad = [tryadd(nid, {"type": "order", "tok": "no_such_medicine", "route": "PO", "h": 60.0}),
               tryadd(nid, {"type": "stop", "tok": "warfarin", "h": 0.5}),
               tryadd(svc.order[0], {"type": "order", "tok": "drug_b", "route": "PO", "h": svc.base[svc.order[0]]["los_h"] + 5})]
        before = list(svc.stays[nid].med["tokens"])
        svc.add(nid, {"type": "order", "tok": "drug_b", "route": "PO", "h": 70.0})
        changed = svc.stays[nid].med["tokens"] != before
        svc.undo(nid)
        undo_ok = changed and svc.stays[nid].med["tokens"] == before
        pid0 = svc.order[0]
        svc.add(pid0, {"type": "order", "tok": "drug_b", "route": "PO", "h": 1.0})
        p0 = next(q for q in svc.data if q["id"] == pid0)
        o0 = [(o[0] * H, None if o[1] is None else o[1] * H, o[2], o[3], o[4]) for o in p0["med"]["orders"]]
        ref0, _ = B.med_stream(0.0, p0["med"]["disch_h"] * H, o0, vocab, random.Random(0), 0, False, collections.Counter())
        ext_ok = ref0 == svc.stays[pid0].med["tokens"] and any(e.get("added") for e in svc.stays[pid0].timeline)
        svc2 = Service(pp, medp, icup, edges)
        persist_ok = (svc2.stays.get(nid) is not None and svc2.stays[nid].med["tokens"] == svc.stays[nid].med["tokens"]
                      and svc2.stays[pid0].med["tokens"] == svc.stays[pid0].med["tokens"])
        c.append((f"editing: a patient built event by event and an extended stay are still exactly the benchmark's streams; the record "
                  f"follows (alert on, then off; both overlapping orders stopped; a topical metronidazole is not an interaction); bad edits "
                  f"refused ({[b_[:28] if b_ else None for b_ in bad]}); undo is exact; saved and reloaded (errors in the script: {errs})",
                  not errs and stream_ok and record_ok and all(bad) and undo_ok and ext_ok and persist_ok))
        # 6. choosing the model: the median run, not the best
        fake = {"runs": {f"med|dp21|run{r}": {"setting": "med", "model": "dp21", "curve": [(s_, {"T1": {"primary": v}}) for s_ in range(4)]}
                         for r, v in enumerate([0.90, 0.97, 0.93, 0.95, 0.91])}}
        c.append((f"the model in use is the median run, not the best ({pick_run(fake, 'med', 'T1')})", pick_run(fake, "med", "T1") == "med|dp21|run2"))
    return c


MUTANTS = ["starts_before_stops", "gap_from_first_event", "read_before_query", "bind_all", "stop_one_when_all", "undo_noop", "no_persist"]


def selftest():
    global MUTANT
    MUTANT = None
    base = _checks()
    for name, ok in base:
        print(f"  {'ok  ' if ok else 'FAIL'} {name}")
    caught = 0
    for m in MUTANTS:
        MUTANT = m
        try:
            failed = [n_ for n_, ok in _checks() if not ok]
        except Exception as e:  # noqa: BLE001
            failed = [f"crash: {type(e).__name__}: {e}"]
        MUTANT = None
        caught += bool(failed)
        print(f"  {'caught' if failed else 'MISSED'}  {m:<21} ({len(failed)} fail: {failed[0][:70] if failed else '-'})")
    ok = all(g for _, g in base) and caught == len(MUTANTS)
    print(f"\nclinic_app self-test: {'ALL PASS' if ok else 'FAILURES'} ({len(base)} checks, {caught}/{len(MUTANTS)} broken versions caught)")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--patients", default=PATIENTS)
    ap.add_argument("--streams", default=STREAMS)
    ap.add_argument("--sweep", default=SWEEP)
    ap.add_argument("--med_ckpt", default=None)
    ap.add_argument("--icu_ckpt", default=None)
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--device", default=ST.bl.DEVICE)
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if not selftest():
        sys.exit("self-test fails; refusing to start")
    streams = os.path.expanduser(a.streams)
    sweep = json.load(open(a.sweep))
    med_key = pick_run(sweep, "med", "T1")
    icu_key = pick_run(sweep, "icu", "T3")
    mdir = os.path.join(streams, "models")
    med_ckpt = a.med_ckpt or os.path.join(mdir, med_key.replace("|", "_") + ".pt")
    icu_ckpt = a.icu_ckpt or os.path.join(mdir, icu_key.replace("|", "_") + ".pt")
    bands_j = json.load(open(os.path.join(streams, "bands.json")))
    edges = {d: v["edges"] for d, v in bands_j.items()}
    build = json.load(open(BUILD)) if os.path.exists(BUILD) else None
    svc = Service(os.path.expanduser(a.patients), med_ckpt, icu_ckpt, edges, a.device, sweep, build)
    svc.med_key, svc.icu_key = med_key, icu_key
    svc.units = {d: v.get("unit", "") for d, v in bands_j.items()}
    print(f"models in use: medicines {med_key}, infusions {icu_key}; {len(svc.data)} stays loaded", flush=True)
    srv = serve(svc, HOST, a.port)
    print(f"MedState is running on this computer only: open http://{HOST}:{a.port}   (Ctrl+C to stop)", flush=True)
    with contextlib.suppress(KeyboardInterrupt):
        srv.serve_forever()


if __name__ == "__main__":
    main()
