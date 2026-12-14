#!/usr/bin/env python3
"""Check every model in models.tsv (and the judge) before submitting, and record prices.

- OpenRouter: confirms each ID exists in the public model list, saves its per-token prices to
  prices.json, and lists the newest IDs from Anthropic/OpenAI/Google so you can update models.tsv.
- NVIDIA NIM: confirms each ID is in the catalog (needs NVIDIA_NIM_API_KEY).
- Ollama: lists which local tags are not pulled yet and prints the pull command.
- --ping sends one tiny request per hosted model (a fraction of a cent) to prove the keys work.

  source /scratch/$USER/onkoloop_secrets.env && python check_models.py [--ping]

Prices are a snapshot from OpenRouter on the day you run this; NIM trial credits are recorded
as 0 USD. Edit prices_override.json to set your own (e.g. a GPU-hour rate for local models).
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import date

import requests

import common

VENDORS = ("anthropic/", "openai/", "google/")


def openrouter_catalog() -> dict:
    r = requests.get("https://openrouter.ai/api/v1/models", timeout=60)
    r.raise_for_status()
    return {m["id"]: m for m in r.json().get("data", [])}


def nim_catalog() -> set:
    key = os.getenv("NVIDIA_NIM_API_KEY") or os.getenv("NVIDIA_API_KEY")
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    r = requests.get("https://integrate.api.nvidia.com/v1/models", headers=headers, timeout=60)
    r.raise_for_status()
    return {m["id"] for m in r.json().get("data", [])}


def ollama_tags() -> set | None:
    host = os.getenv("OLLAMA_HOST", "127.0.0.1:11434")
    host = host if "://" in host else f"http://{host}"
    try:
        r = requests.get(f"{host}/api/tags", timeout=5)
        return {m["name"] for m in r.json().get("models", [])}
    except Exception:
        return common.pulled_ollama_tags()


def ping(model: common.Model) -> str:
    from litellm import completion
    try:
        resp = completion(model=model.litellm_id, messages=[{"role": "user", "content": "Reply OK"}],
                          max_tokens=20, timeout=120)
        return "OK " + (resp.choices[0].message.content or "").strip()[:20]
    except Exception as exc:
        return f"FAIL {type(exc).__name__}: {str(exc)[:160]}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--registry"); ap.add_argument("--judge")
    ap.add_argument("--ping", action="store_true")
    args = ap.parse_args()
    models = common.load_registry(args.registry)
    judge = common.load_judge(args.judge)
    problems = 0

    print("== OpenRouter")
    try:
        cat = openrouter_catalog()
    except Exception as exc:
        cat = None
        print(f"  cannot reach openrouter.ai from {__import__('socket').gethostname()}: {exc}")
        print("  -> IDs not checked. Test with: curl -sS -m 20 -o /dev/null -w '%{http_code}\\n' https://openrouter.ai/api/v1/models")
        print("     If it fails on every node, openrouter.ai is blocked here: ask RCC to allow it, or disable the orf-* lines.")
    prices = {}
    for m in models.values():
        if m.backend != "openrouter":
            continue
        if cat is None:
            print(f"  ?        {m.key:18s} {m.model}  (not checked)"); continue
        info = cat.get(m.model)
        if info is None:
            problems += 1; print(f"  MISSING  {m.key:18s} {m.model}")
            continue
        p = info.get("pricing", {})
        pin, pout = float(p.get("prompt") or 0) * 1e6, float(p.get("completion") or 0) * 1e6
        prices[m.key] = {"usd_per_mtok_in": round(pin, 4), "usd_per_mtok_out": round(pout, 4),
                         "source": "openrouter", "date": str(date.today())}
        print(f"  ok       {m.key:18s} {m.model:40s} ${pin:.2f}/M in  ${pout:.2f}/M out  ctx={info.get('context_length')}")
    if cat:
        print("  newest frontier IDs on OpenRouter (consider updating models.tsv):")
        for vendor in VENDORS:
            newest = sorted((v for k, v in cat.items() if k.startswith(vendor)),
                            key=lambda v: v.get("created", 0), reverse=True)[:4]
            print(f"    {vendor:11s} " + ", ".join(v["id"] for v in newest))
        free = sorted((v for k, v in cat.items() if k.endswith(":free")), key=lambda v: v.get("created", 0), reverse=True)
        print(f"  {len(free)} free (':free') OpenRouter models; newest: " + ", ".join(v["id"] for v in free[:8]))
        print("  (free variants are rate-limited; set MS_WORKERS=1 for them)")

    print("== NVIDIA NIM")
    nim_models = [m for m in models.values() if m.backend == "nim"]
    judge_is_nim = judge.get("model", "").startswith("nvidia_nim/")
    if nim_models or judge_is_nim:
        try:
            nim = nim_catalog()
            for m in nim_models:
                ok = m.model in nim
                problems += not ok
                prices[m.key] = {"usd_per_mtok_in": 0.0, "usd_per_mtok_out": 0.0, "source": "nim trial credits",
                                 "date": str(date.today())}
                print(f"  {'ok     ' if ok else 'MISSING'}  {m.key:18s} {m.model}")
            if judge_is_nim:
                jid = judge["model"].split("/", 1)[1]
                print(f"  {'ok     ' if jid in nim else 'MISSING'}  judge              {jid}")
                problems += jid not in nim
            missing_ids = [m.model for m in nim_models if m.model not in nim] + \
                          ([judge["model"].split("/", 1)[1]] if judge_is_nim and judge["model"].split("/", 1)[1] not in nim else [])
            if missing_ids:
                print(f"  {len(nim)} models in the NIM catalog. Current candidates to use instead:")
                for word in ("nemotron", "llama", "qwen", "deepseek", "gpt-oss", "mistral"):
                    hits = sorted(x for x in nim if word in x.lower())[:6]
                    if hits:
                        print(f"    {word:9s} " + ", ".join(hits))
        except Exception as exc:
            problems += 1; print(f"  cannot list NIM models: {exc} (is NVIDIA_NIM_API_KEY set?)")

    print("== Google Gemini (AI Studio)")
    gem_models = [m for m in models.values() if m.backend == "gemini"]
    if gem_models:
        key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not key:
            problems += 1; print("  GEMINI_API_KEY not set (get one free at aistudio.google.com/apikey)")
        else:
            try:
                r = requests.get("https://generativelanguage.googleapis.com/v1beta/models", params={"key": key,
                                 "pageSize": 1000}, timeout=60)
                r.raise_for_status()
                names = {m["name"].split("/", 1)[1] for m in r.json().get("models", [])}
                for m in gem_models:
                    ok = m.model in names
                    problems += not ok
                    prices[m.key] = {"usd_per_mtok_in": 0.0, "usd_per_mtok_out": 0.0, "source": "gemini free tier",
                                     "date": str(date.today())}
                    print(f"  {'ok     ' if ok else 'MISSING'}  {m.key:18s} {m.model}")
                print("  available: " + ", ".join(sorted(n for n in names if n.startswith("gemini"))[-10:]))
            except Exception as exc:
                problems += 1; print(f"  cannot list Gemini models: {exc}")

    print("== Judge")
    gen_ids = {m.litellm_id for m in models.values()} | {m.model for m in models.values()}
    if judge["model"] in gen_ids:
        problems += 1; print(f"  PROBLEM judge {judge['model']} is also an evaluated model")
    else:
        print(f"  ok       fixed judge = {judge['provider']}/{judge['model']}")
    if judge["model"].startswith("openrouter/") and cat and judge["model"].split("/", 1)[1] not in cat:
        problems += 1; print("  MISSING  judge ID not on OpenRouter")

    print("== Local Ollama models")
    tags = ollama_tags()
    local = [m for m in models.values() if m.backend == "ollama"]
    if tags is None:
        print("  could not read pulled tags: OLLAMA_MODELS is not set. Run: export ONKOLOOP_HPC_CONFIG=/scratch/$USER/hpc.env; "
              "source experiments/hpc/paths.sh")
    else:
        missing = [m.model for m in local if m.model not in tags and f"{m.model}:latest" not in tags]
        for m in local:
            print(f"  {'MISSING' if m.model in missing else 'ok     '}  {m.key:18s} {m.model:16s} ngpus={m.ngpus}")
        if "nomic-embed-text:latest" not in tags and "nomic-embed-text" not in tags:
            missing.append("nomic-embed-text")
            print("  MISSING  embedding model nomic-embed-text (used for retrieval)")
        if missing:
            print(f'  pull on a login node:\n    ONKO_OLLAMA_MODEL_TAGS="{" ".join(missing)}" '
                  "bash experiments/hpc/setup_ollama.sh")

    for m in local:
        prices.setdefault(m.key, {"usd_per_gpu_hour": float(os.getenv("MS_GPU_HOUR_USD", "0")),
                                  "source": "MS_GPU_HOUR_USD (0 = not costed)", "date": str(date.today())})
    override = common.HERE / "prices_override.json"
    if override.is_file():
        for key, val in json.loads(override.read_text()).items():
            prices.setdefault(key, {}).update(val)
    common.write_json(common.HERE / "prices.json", prices)
    print(f"Saved {common.HERE / 'prices.json'}")

    if args.ping:
        print("== Ping hosted models")
        for m in [m for m in models.values() if m.hosted]:
            print(f"  {m.key:18s} {ping(m)}")
        if judge.get("provider") == "litellm":
            from litellm import completion
            try:
                completion(model=judge["model"], messages=[{"role": "user", "content": "Reply OK"}], max_tokens=20)
                print(f"  {'judge':18s} OK")
            except Exception as exc:
                print(f"  {'judge':18s} FAIL {exc}")
    print(f"\n{problems} problem(s).")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
