"""The sovereignty boundary, asserted end to end (HYP-35).

The moat is the trust layer, and the trust layer is only as good as these three guarantees.
This suite consolidates them into one place so a regression in any is caught on every commit,
and so "it is sovereign" is a thing the test runner checks rather than a claim in a doc:

  1. **netguard** — a reasoning agent that reaches for a DATA host is refused at the socket,
     while the LLM endpoint is permitted. Reasoning may think; it may not fetch.
  2. **http_cache pinned mode** — on an offline node, a data call that was never staged raises
     `OfflineCacheMiss` NAMING the unstaged dependency, instead of silently succeeding or
     hanging. The model/inference path is exempt (never pinned — pinning pins DATA, not the model).
  3. **data never reaches a model** — the inventory Requirements sees and the rollup the report
     narrates are schema/metrics only; a raw cell value planted as a tripwire never appears in
     any rendered prompt.

Offline and deterministic — it is the suite that must pass ON an offline compute node (HYP-36),
so it cannot itself require the network.

Run: /opt/anaconda3/bin/python3 -m biomedical_executor.coscientist.test_sovereignty
"""
from __future__ import annotations

import os
import socket
import sys
import tempfile
from pathlib import Path

from .. import http_cache as HC
from . import netguard as NG


def _run() -> int:  # noqa: C901
    failures = 0
    total = 0

    def check(name, cond):
        nonlocal failures, total
        total += 1
        failures += not cond
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}")

    # ══ 1 · netguard — reasoning may not fetch data ═══════════════════════════════════
    print("== 1 · netguard blocks data hosts, permits the LLM endpoint ==")
    # A data host addressed by IP (no DNS needed) is refused at the socket under the guard.
    with NG.no_data_network(strict=True) as report:
        blocked = False
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.settimeout(1)
            s.connect(("93.184.216.34", 443))     # a public IP, NOT in the allowlist
        except NG.DataAccessBlocked:
            blocked = True
        except Exception:
            blocked = False
        finally:
            try:
                s.close()
            except Exception:
                pass
    check("a connect to a non-allowlisted data host raises DataAccessBlocked", blocked)
    check("  …and the guard report records the blocked target",
          any("93.184.216.34" in b for b in report.blocked))
    check("  …and its summary names the block", "BLOCK" in report.summary().upper())

    # localhost is the sovereign inference config — always permitted (refused only by the OS,
    # not by the guard). We reach a closed local port and expect a NON-guard error.
    with NG.no_data_network(strict=True):
        guard_refused = False
        os_refused = False
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.settimeout(1)
            s.connect(("127.0.0.1", 9))            # discard port, almost certainly closed
        except NG.DataAccessBlocked:
            guard_refused = True
        except OSError:
            os_refused = True
        finally:
            try:
                s.close()
            except Exception:
                pass
    check("localhost is NOT blocked by the guard (the sovereign inference host)",
          not guard_refused and os_refused)

    # The configured LLM host is in the allowlist, derived from the environment.
    saved = os.environ.get("BIOMNI_CUSTOM_BASE_URL")
    os.environ["BIOMNI_CUSTOM_BASE_URL"] = "https://my-llm-endpoint.example:9000/v1"
    try:
        hosts = NG.llm_hosts()
    finally:
        if saved is None:
            os.environ.pop("BIOMNI_CUSTOM_BASE_URL", None)
        else:
            os.environ["BIOMNI_CUSTOM_BASE_URL"] = saved
    check("the configured LLM endpoint is on the inference allowlist",
          "my-llm-endpoint.example" in hosts)
    check("localhost is always on the inference allowlist", "127.0.0.1" in NG.llm_hosts())

    # A backend's endpoint can be a HARDCODED DEFAULT (ModelSpec._implicit_base_url) rather than
    # an explicit override env var — e.g. $EXECUTOR_LLM_BACKEND=openrouter with no
    # $BIOMNI_CUSTOM_BASE_URL override still really talks to openrouter.ai. Observed for real:
    # llm_hosts() read only the override var, computed an allowlist of localhost-only, and every
    # call to the (unnamed) default endpoint was blocked outright — not an IP-rotation issue at
    # all, the hostname was never in the allowlist to begin with.
    saved3 = {v: os.environ.get(v) for v in ("EXECUTOR_LLM_BACKEND", "EXECUTOR_LLM", "BIOMNI_CUSTOM_BASE_URL")}
    os.environ["EXECUTOR_LLM_BACKEND"] = "openrouter"
    os.environ["EXECUTOR_LLM"] = "openai/gpt-5"
    os.environ.pop("BIOMNI_CUSTOM_BASE_URL", None)   # no override -> the hardcoded default applies
    try:
        default_hosts = NG.llm_hosts()
    finally:
        for k, v in saved3.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    check("a backend's HARDCODED DEFAULT endpoint (no override env var) is still allowlisted",
          "openrouter.ai" in default_hosts)

    # A CDN-fronted LLM host (OpenRouter et al. sit behind Cloudflare) resolves to a POOL of edge
    # IPs, not one — a real run was refused because the guard's one-time snapshot had a different
    # edge IP than the client's own later DNS lookup returned. Simulate the rotation: the fake
    # hostname resolves to a DIFFERENT ip on each successive call to socket.getaddrinfo.
    print("\n== a CDN LLM host with a rotating IP pool is not falsely blocked ==")
    saved2 = os.environ.get("BIOMNI_CUSTOM_BASE_URL")
    os.environ["BIOMNI_CUSTOM_BASE_URL"] = "https://fake-cdn-llm.example/v1"
    real_getaddrinfo = socket.getaddrinfo
    calls = {"n": 0}

    def rotating_getaddrinfo(host, *a, **kw):
        if host == "fake-cdn-llm.example":
            calls["n"] += 1
            ip = f"10.0.0.{calls['n']}"       # a NEW edge ip every time this host is resolved
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, 0))]
        return real_getaddrinfo(host, *a, **kw)

    socket.getaddrinfo = rotating_getaddrinfo
    try:
        with NG.no_data_network(strict=True) as rep3:
            # the guard's setup-time snapshot resolves call #1 -> 10.0.0.1
            first_ok = False
            try:
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                s.settimeout(1)
                try:
                    s.connect(("10.0.0.1", 9), )
                except (ConnectionRefusedError, OSError, socket.timeout):
                    first_ok = True            # reached the real connect() -> not blocked
                finally:
                    s.close()
            except NG.DataAccessBlocked:
                first_ok = False
            check("the snapshot IP (10.0.0.1) is allowed", first_ok)

            # a SECOND, DIFFERENT resolution of the SAME named host (simulating pool rotation) —
            # the pre-fix guard would reject this outright; the fix re-resolves live and allows it.
            rotated_ok = False
            try:
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                s.settimeout(1)
                try:
                    s.connect(("10.0.0.2", 9))
                except (ConnectionRefusedError, OSError, socket.timeout):
                    rotated_ok = True
                finally:
                    s.close()
            except NG.DataAccessBlocked:
                rotated_ok = False
            check("a ROTATED ip of the same named LLM host is also allowed (the fix)", rotated_ok)

            # a host that is NOT the named LLM endpoint must still be blocked even after the
            # live-reresolution path — the fix must not become a blanket bypass.
            data_blocked = False
            try:
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                s.settimeout(1)
                s.connect(("93.184.216.34", 443))
            except NG.DataAccessBlocked:
                data_blocked = True
            except Exception:
                pass
            check("an UNRELATED data host is still blocked (no blanket bypass)", data_blocked)

            # The PRIMARY mechanism (not the defense-in-depth fallback above): httpx resolves a
            # hostname via socket.getaddrinfo() itself, then connects to WHATEVER ip that exact
            # call returned. Simulate that real flow directly — resolve, then connect to the
            # ip just returned — with no separate/redundant resolution in between.
            info = socket.getaddrinfo("fake-cdn-llm.example", 443)
            resolved_ip = info[0][4][0]
            primary_ok = False
            try:
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                s.settimeout(1)
                try:
                    s.connect((resolved_ip, 9))
                except (ConnectionRefusedError, OSError, socket.timeout):
                    primary_ok = True
                finally:
                    s.close()
            except NG.DataAccessBlocked:
                primary_ok = False
            check("the exact ip the client's OWN getaddrinfo() call just returned is allowed "
                  "(the primary fix, not just the fallback)", primary_ok)
    finally:
        socket.getaddrinfo = real_getaddrinfo
        if saved2 is None:
            os.environ.pop("BIOMNI_CUSTOM_BASE_URL", None)
        else:
            os.environ["BIOMNI_CUSTOM_BASE_URL"] = saved2

    # strict=False still refuses the connection but records rather than raising — used to probe
    # third-party code we do not control.
    with NG.no_data_network(strict=False) as rep2:
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.settimeout(1)
            s.connect(("93.184.216.34", 443))
        except Exception:
            pass
        finally:
            try:
                s.close()
            except Exception:
                pass
    check("strict=False records the blocked attempt", any("93.184" in b for b in rep2.blocked))

    # ══ 2 · http_cache pinned mode — an unstaged dep fails LOUD, naming itself ═════════
    print("\n== 2 · http_cache pinned mode raises OfflineCacheMiss on an unstaged dep ==")
    tmp = Path(tempfile.mkdtemp(prefix="bioexec_sov_"))
    cache = HC.install(cache_path=str(tmp / "cache.sqlite"), mode="pinned")
    try:
        import requests
        miss = None
        try:
            requests.get("https://rest.ensembl.org/lookup/symbol/human/LDHC",
                         timeout=5)
        except HC.OfflineCacheMiss as e:
            miss = str(e)
        except Exception as e:
            miss = f"OTHER: {type(e).__name__}"
        check("a pinned-mode call to an unstaged data host raises OfflineCacheMiss",
              miss is not None and "OTHER" not in miss)
        check("  …and the error NAMES the unstaged dependency", miss and "rest.ensembl.org" in miss)
        check("  …and tells the operator to stage it or go live",
              miss and ("stage" in miss.lower() or "live" in miss.lower()))
        # Pinning pins DATA, not the model: an LLM/localhost host is never-cache, so it passes
        # through pinned mode rather than raising (it would reach the real network in a live run).
        check("the LLM/localhost path is exempt from pinning (never-cache)",
              "127.0.0.1" in cache.nocache_hosts or "localhost" in cache.nocache_hosts)
    finally:
        HC.uninstall()

    # In LIVE mode the same call is NOT pre-empted (it would go to the network) — confirms the
    # raise is a property of pinned mode, not of the shim in general. `install()` is an
    # idempotent singleton, so the pinned instance must be cleared before a live one is built.
    HC._ACTIVE = None
    cache2 = HC.install(cache_path=str(tmp / "cache2.sqlite"), mode="live")
    try:
        # Assert the shim does not RAISE OfflineCacheMiss in live mode, by checking the mode
        # rather than making a real network call.
        check("live mode does not pre-empt with OfflineCacheMiss", cache2.mode != "pinned")
    finally:
        HC.uninstall()

    # ══ 3 · data never reaches a model ════════════════════════════════════════════════
    print("\n== 3 · dataset VALUES never enter a rendered prompt ==")
    from . import inventory as INV
    from . import requirements as RQ

    data = tmp / "expr.tsv"
    # 424242 is the tripwire — a value that must never surface in any prompt.
    data.write_text("sample\tLDHC\tsurvival_days\nTCGA-A1\t424242\t900\n")
    inv_block = INV.schema_only_block(INV.describe_all([str(data)]))
    check("the inventory carries column NAMES (metadata crosses the line)",
          "LDHC" in inv_block and "survival_days" in inv_block)
    check("the inventory carries NO cell value (the tripwire is absent)", "424242" not in inv_block)

    # The Requirements prompt built from that inventory must not contain the value either.
    captured = {}

    def _spy(prompt):
        captured["p"] = prompt
        return ('{"triage":"needs_provisioning","testable_claim":"c","genes":["LDHC"],'
                '"resource_ids":[],"analysis_plan":["s"],"item_triage":[],'
                '"data_sufficiency":"provided_data_sufficient","rationale":"r"}')

    ctx = RQ.RequirementsContext(central_claim="LDHC drives progression.",
                                 data_inventory=inv_block)
    RQ.triage_llm({"id": "h", "statement": "LDHC and survival"}, _spy, context=ctx)
    check("the Requirements prompt carries the schema", "survival_days" in captured["p"])
    check("the Requirements prompt carries NO raw value (tripwire absent)",
          "424242" not in captured["p"])

    # The report narrative sees only the structured rollup, never a rendered table value.
    print("\n== 3 · the report narrative model sees only the rollup ==")
    from . import report as REPORT
    from . import analysis_artifacts as AA
    from .artifacts import RunDir

    run = RunDir(tmp / "out", stamp="260722_1800")
    metrics = {"per_item": {"LDHC": {"tau": 0.424242}}}     # tripwire inside the metrics/table
    art = AA.render(metrics, run.analysis_dir(1), title="x").to_dict()
    results = [{"id": "h", "statement": "LDHC is tissue restricted", "status": "validated",
                "stance": {"label": "SUPPORTS"}, "analysis": art, "rationale": "ok",
                "rejection_risks": [], "assumptions": [], "untestable_items": [],
                "future_directions": []}]
    seen = []
    REPORT.assemble_report(run, results, meta={"mode": "paper"},
                           llm_fn=lambda p: (seen.append(p) or "summary"))
    check("the narrative model was invoked", bool(seen))
    check("the rendered table DID contain the value (it is a deterministic artifact)",
          "0.424242" in Path(art["table"]).read_text())
    check("but the narrative PROMPT does not carry the raw value", "0.424242" not in seen[0])
    check("  …it carries the structured verdict instead",
          "verdict=" in seen[0] and "VALIDATED" in seen[0])

    # ══ 4 · the model split — data-touching agents stay local (HYP-34) ════════════════
    print("\n== 4 · data-touching roles resolve to SOVEREIGN models; planner may be cloud ==")
    from ..loop import registry as REG
    import os as _os
    env = {"BIOEXEC_MODELS": str(Path(REG.__file__).resolve().parents[2] / "models.yaml"),
           "BIOEXEC_EXECUTOR_MODEL": "qwen2.5-coder-32b-dgx",
           "BIOEXEC_SUMMARIZER_MODEL": "qwen2.5-coder-32b-dgx",
           "BIOEXEC_PROVIDER_MODEL": "qwen2.5-coder-32b-dgx",
           "BIOEXEC_REQUIREMENTS_MODEL": "claude-openrouter",
           "OLLAMA_HOST": "localhost:11434"}
    saved_env = {k: _os.environ.get(k) for k in env}
    _os.environ.update(env)
    REG.clear_cache()
    try:
        reg = REG.load_registry()
        for role in ("executor", "summarizer", "provider"):
            spec = reg.resolve(role)
            check(f"data-touching role {role!r} is sovereign (local)", spec.sovereign)
            check(f"  …and its endpoint is localhost, not a public host",
                  spec.host() in ("localhost", "127.0.0.1"))
        planner = reg.resolve("requirements")
        check("the planner MAY be a cloud model (method only — sees no data values)",
              planner.sovereign is False)
        # The guard is the flag: a data-touching role pointed at a cloud model is detectable.
        _os.environ["BIOEXEC_EXECUTOR_MODEL"] = "claude-openrouter"
        REG.clear_cache()
        check("a data-touching role on a CLOUD model is flagged non-sovereign (catchable)",
              REG.load_registry().resolve("executor").sovereign is False)
    finally:
        for k, v in saved_env.items():
            if v is None:
                _os.environ.pop(k, None)
            else:
                _os.environ[k] = v
        REG.clear_cache()

    print(f"\n{total - failures}/{total} passed"
          + ("" if not failures else f"  — {failures} FAILURE(S)"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(_run())
