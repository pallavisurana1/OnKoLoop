#!/usr/bin/env python3
"""Write small synthetic SciFact / P-Bench / BiomniBench-DA fixtures in the on-disk layouts the
runners read, plus a test registry, judge and prices. Synthetic data only; for the self-test."""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

root = Path(sys.argv[1]); root.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "generator"))
from onkoloop.pbench import PBENCH_REVISION  # noqa: E402

rng = random.Random(3)
# --- SciFact
sf = root / "data" / "scifact"; sf.mkdir(parents=True, exist_ok=True)
corpus, claims = [], []
for d in range(30):
    corpus.append({"doc_id": d, "title": f"Study {d}", "abstract": [f"Sentence {i} about gene {d}." for i in range(4)]})
labels = ["SUPPORT", "CONTRADICT", "NOT_ENOUGH_INFO"]
for c in range(30):
    lab = labels[c % 3]
    ev = {} if lab == "NOT_ENOUGH_INFO" else {str(c): [{"sentences": [0, 1], "label": lab}]}
    claims.append({"id": c, "claim": f"Gene {c} affects tumour growth [gold:{lab}]", "evidence": ev, "cited_doc_ids": [c]})
(sf / "corpus.jsonl").write_text("\n".join(json.dumps(x) for x in corpus) + "\n")
(sf / "claims_dev.jsonl").write_text("\n".join(json.dumps(x) for x in claims) + "\n")

# --- P-Bench (cache layout used by onkoloop.pbench, plus the offline task index)
pb = root / "data" / "pbench"; rev = pb / PBENCH_REVISION
splits, index = {}, []
for i in range(12):
    cat = ["t_test", "binomial_test", "chi_square"][i % 3]
    src = "biodsa" if i % 2 == 0 else "dfeep"
    tid = f"{cat}/{src}__fixture__task_{i}"
    diff = "Easy" if i < 8 else "Hard"
    t = rev / "tasks" / cat / f"{src}__fixture__task_{i}"; t.mkdir(parents=True, exist_ok=True)
    shift = 0.8 if i % 3 == 0 else 0.0
    rows = ["group_a,group_b"] + [f"{rng.gauss(0,1):.3f},{rng.gauss(shift,1):.3f}" for _ in range(40)]
    (t / "dataset.csv").write_text("\n".join(rows) + "\n")
    (t / "question.txt").write_text("Is the mean of group_b different from group_a? Two-sided test.\n")
    (t / "answer_key.json").write_text(json.dumps({"p_value": 0.01 if shift else 0.5,
                                                   "decision": "reject" if shift else "fail_to_reject"}))
    splits[tid] = diff
    index.append({"task_id": tid, "category": cat, "source_domain": src, "difficulty": diff})
(rev / "splits.json").write_text(json.dumps(splits))
(pb / "task_index.json").write_text(json.dumps(index))

# --- BiomniBench-DA
bm = root / "data" / "biomnibench_da"; (bm / "t1").mkdir(parents=True, exist_ok=True); (bm / "t2").mkdir(exist_ok=True)
for t in ("t1", "t2"):
    (bm / t / "expr.csv").write_text("gene,tumor,normal\n" + "\n".join(f"G{i},{rng.random():.3f},{rng.random():.3f}" for i in range(20)))
tasks = [{"task_id": t, "question": f"Is expression higher in tumor than normal ({t})?",
          "rubric": [{"item": "uses a paired test", "points": 2}, {"item": "reports effect size", "points": 1}],
          "data_files": [f"{t}/expr.csv"]} for t in ("t1", "t2")]
(bm / "tasks.jsonl").write_text("\n".join(json.dumps(t) for t in tasks) + "\n")

# --- BioDSA-1K (tasks + cBioPortal-style study folders)
bd = root / "data" / "biodsa1k"; bd.mkdir(parents=True, exist_ok=True)
cb = root / "data" / "public" / "cbioportal"
recs = []
for i in range(12):
    study = f"fixture_study_{i % 3}"
    (cb / study).mkdir(parents=True, exist_ok=True)
    (cb / study / "data_clinical_patient.txt").write_text(
        "#comment\nPATIENT_ID\tOS_MONTHS\tTP53\n" + "\n".join(f"P{j}\t{rng.uniform(1, 90):.1f}\t{j % 2}" for j in range(30)))
    gold = ["supported", "not_supported", "not_verifiable"][i % 3]
    recs.append({"task_id": f"bd{i}", "hypothesis": f"TP53 mutation shortens survival [gold:{gold}]",
                 "label": {"supported": True, "not_supported": False}.get(gold, "not verifiable"), "dataset_ids": [study]})
(bd / "tasks.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n")

# --- registry, judge, prices
(root / "models.tsv").write_text(
    "# test registry (fake Ollama server)\n"
    "small\tollama\tfake-small:1b\tFake Small 1B\tlocal\tTest\t1\t-\n"
    "large\tollama\tfake-large:70b\tFake Large 70B\tlocal\tTest\t2\t-\n"
    "frontier\tollama\tfake-large:70b\tFake Frontier\tfrontier\tTest\t0\t-\n")
(root / "judge.json").write_text(json.dumps({"provider": "ollama", "model": "fake-judge:8b"}))
(root / "prices.json").write_text(json.dumps({"frontier": {"usd_per_mtok_in": 3.0, "usd_per_mtok_out": 15.0},
                                              "large": {"usd_per_gpu_hour": 2.0}, "small": {"usd_per_gpu_hour": 2.0}}))
print(f"fixtures in {root}")
