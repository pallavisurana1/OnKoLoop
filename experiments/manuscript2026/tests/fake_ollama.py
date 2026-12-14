#!/usr/bin/env python3
"""Offline stand-in for an Ollama server, for the self-test only (no real model, no science).

Answers each manuscript2026 prompt type with well-formed, model-dependent output and reports
token counts, so every runner, the stage/usage accounting and the figure code can be exercised
end to end without GPUs, API keys or internet.  Usage: python fake_ollama.py PORT
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "generator"))
from onkoloop.llm import MockLLM  # noqa: E402

MODELS = ["fake-small:1b", "fake-large:70b", "fake-judge:8b", "nomic-embed-text:latest"]
SKILL = {"fake-small:1b": 0.55, "fake-large:70b": 0.85, "fake-judge:8b": 0.7}


def rng_for(model: str, prompt: str) -> random.Random:
    return random.Random(int(hashlib.md5((model + prompt[-400:]).encode()).hexdigest()[:8], 16))


def answer(model: str, prompt: str, json_mode: bool) -> str:
    r, skill = rng_for(model, prompt), SKILL.get(model, 0.6)
    if json_mode and "conservative claim ledger" in prompt:
        text = re.sub(r"\\u([0-9a-fA-F]{4})", lambda m: chr(int(m.group(1), 16)), prompt)
        text = " ".join(text.replace("\\n", " ").replace("\\t", " ").split())
        sents = [x.strip() for x in re.split(r"(?<=[.!?])\s+", text)
                 if 12 <= len(x.split()) <= 45 and not re.search(r'[{}"\[\]#]', x)]
        picks = sents[:: max(1, len(sents) // 4)][:4]
        return json.dumps({"claims": [{"claim": x[:190], "claim_type": "association", "scope": "reported cohort",
                                       "entities": [], "direction": "increase", "status": "finding",
                                       "excerpt": x[:290], "caveat": "fake"} for x in picks]})
    if "verifying a scientific claim" in prompt:
        m = re.search(r"\[gold:(\w+)\]", prompt)  # fixtures embed the gold label so skill is controllable
        gold = m.group(1) if m else "NOT_ENOUGH_INFO"
        label = gold if r.random() < skill else r.choice(["SUPPORT", "CONTRADICT", "NOT_ENOUGH_INFO"])
        return json.dumps({"label": label, "rationale_sentences": [0] if label != "NOT_ENOUGH_INFO" else []})
    if "biostatistician" in prompt or "previous script failed" in prompt:
        if "previous script failed" not in prompt and r.random() > skill + 0.2:
            return "```python\nimport pandas as pd\nprint(undefined_name)\n```"  # exercise the repair loop
        return ("```python\nimport json\nimport pandas as pd\nfrom scipy import stats\n"
                "df = pd.read_csv(DATA_PATH)\nnum = df.select_dtypes('number')\n"
                "a, b = num.iloc[:, 0], num.iloc[:, 1] if num.shape[1] > 1 else num.iloc[:, 0] * 0\n"
                "p = float(stats.ttest_ind(a, b).pvalue)\n"
                "print(json.dumps({'p_value': min(1.0, max(0.0, p)), 'method': 'Welch t-test'}))\n```")
    if "Judge a hypothesis taken from a published cancer study" in prompt:
        gold = "supported" if " shortens " in prompt else r.choice(["not_supported", "not_verifiable"])
        dec = gold if r.random() < skill else r.choice(["supported", "not_supported", "not_verifiable"])
        return json.dumps({"decision": dec, "rationale": "fake"})
    if "testing a published hypothesis on cBioPortal" in prompt:
        if "Step 1 code" not in prompt:
            return json.dumps({"action": "code", "code": "import pandas as pd, glob\n"
                               "f = glob.glob('*/data_clinical_patient.txt')[0]\n"
                               "print(pd.read_csv(f, sep='\\t', comment='#').describe())"})
        m = re.search(r"\[gold:(\w+)\]", prompt)
        gold = m.group(1) if m else "supported"
        dec = gold if r.random() < skill else r.choice(["supported", "not_supported", "not_verifiable"])
        return json.dumps({"action": "final", "answer": json.dumps({"decision": dec, "test": "log-rank", "p_value": 0.03})})
    if "solving a data-analysis task" in prompt:
        if "Step 1 code" not in prompt:
            return json.dumps({"action": "code", "code": "import pandas as pd, glob\n"
                               "f = sorted(glob.glob('*.csv'))[0]\nprint(pd.read_csv(f).describe())"})
        return json.dumps({"action": "final", "answer": f"Mean expression differs between groups (model {model})."})
    if "grading a data-analysis answer" in prompt:
        return json.dumps({"items": [{"criterion": "correct test", "score": round(r.uniform(skill - .3, skill), 2), "weight": 2},
                                     {"criterion": "states effect size", "score": round(r.uniform(0.2, 1), 2), "weight": 1}],
                           "overall": 60})
    if json_mode and "strict peer reviewer" in prompt:
        b = SKILL.get(model, 0.6)
        return json.dumps({k: round(min(1, max(0, r.gauss(b * 0.9, 0.08))), 3) for k in
                           ("novelty", "feasibility", "support", "falsifiability", "specificity")} |
                          {"risk": 0.3, "brief_review": "fake review", "rejection_risks": []})
    text = MockLLM().generate(prompt, json_mode=json_mode)
    if json_mode and '"hypotheses"' in text:
        obj = json.loads(text)
        for h in obj["hypotheses"]:
            h["statement"] = (f"IDO1-driven kynurenine signalling recruits regulatory T cells via AhR in "
                              f"tumour ({model}, variant {r.randint(1, 99)}).")
            h["experiment_plan"] = h["experiment_plan"] + ["Use vehicle and scramble negative control with replicate cohorts."] \
                if skill > 0.7 else h["experiment_plan"]
        return json.dumps(obj)
    return text


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):  # quiet
        pass

    def _send(self, obj):
        body = json.dumps(obj).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

    def do_GET(self):
        if self.path.startswith("/api/tags"):
            self._send({"models": [{"name": m, "model": m, "digest": hashlib.md5(m.encode()).hexdigest(),
                                    "capabilities": ["embedding"] if "embed" in m else ["completion"]} for m in MODELS]})
        else:
            self.send_error(404)

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        req = json.loads(self.rfile.read(n) or b"{}")
        model = req.get("model", "")
        if self.path.startswith("/api/embeddings"):
            return self._send({"embedding": MockLLM().embed([req.get("prompt", "")])[0]})
        if self.path.startswith("/api/chat"):
            prompt = "\n".join(m.get("content", "") for m in req.get("messages", []))
        else:
            prompt = req.get("prompt", "")
        time.sleep(0.01)
        out = answer(model, prompt, req.get("format") == "json")
        usage = {"prompt_eval_count": len(prompt) // 4, "eval_count": len(out) // 4,
                 "total_duration": int(5e7), "load_duration": 0}
        if self.path.startswith("/api/chat"):
            return self._send({"message": {"role": "assistant", "content": out}, **usage})
        return self._send({"response": out, **usage})


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), Handler).serve_forever()
