"""The paper's central claim, and where each derived hypothesis stands relative to it.

A paper-mode run carries **two independent judgments** per hypothesis, and conflating them
loses the science:

  * **Stance** — SUPPORTS / NEUTRAL / NON_SUPPORTING of the paper's central claim. A
    *reasoning* judgment about the paper, made here, at generation time.
  * **Validation** — validated / not-validated / uncertain. An *evidence* judgment about the
    world, made later by the Executor against data.

Their combination is what a reader wants: "supports the paper *and* validated" is
confirmation; "supports the paper but *not* validated" flags a claim the paper leans on that
the data does not back; "neutral but validated" is a side-finding.

**Why this is new code rather than a rename** (HYP-15 spike). The generator's `support_score`
looks like stance and is not. Its critic prompt never defines the metric, never sees the
paper's claim, and scores *how well the evidence supports the hypothesis* — so a hypothesis
that flatly contradicts the paper but is well evidenced scores HIGH. Low support is not
non-supporting. Reusing it would invert the label on exactly the hypotheses worth surfacing.

**Stance is recorded, never scored.** It must not enter `overall_score` or the top-5 ranking:
a well-formed non-supporting hypothesis is among the most valuable outputs, and ranking on
agreement would build confirmation bias into the selection. `generator.rank_and_extract`
enforces that, and `test_scoring.py` asserts it.

Sovereign by default: both steps have deterministic fallbacks and never require a backend.
The deterministic stance is deliberately conservative — it answers NEUTRAL unless the signal
is unambiguous, because a confidently wrong stance label is worse than an honest "unclear".
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

#: The three stances. `UNKNOWN` is the honest fourth state for when no claim could be read.
SUPPORTS = "SUPPORTS"
NEUTRAL = "NEUTRAL"
NON_SUPPORTING = "NON_SUPPORTING"
UNKNOWN = "UNKNOWN"
STANCE_VALUES = (SUPPORTS, NEUTRAL, NON_SUPPORTING, UNKNOWN)

#: How much of the paper the claim extractor reads. The central claim lives in the abstract
#: and the end of the introduction; feeding a whole 41-page PDF costs tokens and buries it.
_HEAD_CHARS = 9000


@dataclass
class CentralClaim:
    """The paper's own thesis — what its derived hypotheses are for or against."""
    statement: str = ""
    source: str = ""                 # which file it came from
    decided_by: str = "none"         # llm | deterministic | none
    evidence: list[str] = field(default_factory=list)   # quoted lines it was read from
    note: str = ""

    @property
    def known(self) -> bool:
        return bool(self.statement.strip())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Stance:
    """One hypothesis's position relative to the central claim."""
    label: str = UNKNOWN
    rationale: str = ""
    decided_by: str = "none"         # llm | deterministic | none

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ── reading the paper ────────────────────────────────────────────────────────────────
def read_paper_text(path: str | Path) -> str:
    """Paper text, reusing the generator package's reader so there is ONE PDF path.

    Her `onko_loop.loaders.read_paper` already handles PDF (PyMuPDF) and plain text,
    and it is the reader that produced the hypotheses. Extracting the central claim with a
    *different* reader would risk reading a different document than the one the hypotheses
    came from. Falls back to a plain read only when her package is unavailable.
    """
    p = Path(path)
    try:
        from onko_loop.loaders import read_paper
        return read_paper(str(p))
    except Exception:
        if p.suffix.lower() == ".pdf":
            return ""     # no reader available; the caller records this as UNKNOWN
        try:
            return p.read_text(errors="ignore")
        except OSError:
            return ""


# ── extracting the central claim ─────────────────────────────────────────────────────
_CLAIM_PROMPT = """You are reading a scientific paper to identify its CENTRAL CLAIM.

The central claim is the paper's own main thesis — the one assertion the paper exists to \
argue. Not the topic, not the methods: the claim a reader would disagree with if they \
disagreed with the paper.

PAPER (opening section)
{text}

Return ONLY a JSON object:
{{
  "central_claim": "one sentence, in the paper's own terms",
  "evidence": ["up to 2 short quoted phrases from the text that state it"]
}}
"""

#: Sentence patterns that announce a thesis. Used by the deterministic fallback.
_CLAIM_CUES = (
    "we show that", "we demonstrate that", "we report that", "here we show",
    "we find that", "we identify", "our results show", "our findings show",
    "this study demonstrates", "we propose that", "we conclude that",
    "these results indicate", "we establish that", "taken together",
)


def extract_central_claim(paper: str | Path | None, *,
                          llm_fn: Optional[Callable[[str], str]] = None) -> CentralClaim:
    """Read the paper's central claim. Never raises; an unreadable paper yields `known=False`.

    Shared with the Requirements context contract (§5), where the central claim is the first
    field — so this is built once and used by both, not twice.
    """
    if paper is None:
        return CentralClaim(note="no paper supplied (data+prompt mode has no paper)")
    text = read_paper_text(paper)
    if not text.strip():
        return CentralClaim(source=str(paper),
                            note="paper text could not be read (no PDF extractor available?)")

    head = text[:_HEAD_CHARS]
    if llm_fn is not None:
        try:
            obj = _parse_json(llm_fn(_CLAIM_PROMPT.format(text=head)))
            claim = str((obj or {}).get("central_claim", "")).strip()
            if claim:
                return CentralClaim(
                    statement=claim[:600], source=str(paper), decided_by="llm",
                    evidence=[str(e)[:300] for e in (obj.get("evidence") or [])][:2])
        except Exception as e:
            # Fall through to the deterministic reader, but SAY the model was asked and failed
            # — otherwise a deterministic claim reads as a design choice rather than a fallback.
            det = _claim_deterministic(head, str(paper))
            det.note = (det.note + f" | LLM extraction failed: {type(e).__name__}: {e}").strip(" |")
            return det
    return _claim_deterministic(head, str(paper))


def _claim_deterministic(text: str, source: str) -> CentralClaim:
    """Pick the sentence that announces the thesis, by cue phrase.

    Conservative: with no cue it takes the first substantial sentence of the opening and says
    so in `note`, rather than pretending to have found a thesis. A wrong central claim would
    mislabel every stance downstream, so the uncertainty is surfaced, not hidden.
    """
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.strip()) > 40]
    for sent in sentences:
        low = sent.lower()
        for cue in _CLAIM_CUES:
            if cue in low:
                return CentralClaim(statement=sent[:600], source=source,
                                    decided_by="deterministic", evidence=[sent[:300]],
                                    note=f"matched thesis cue {cue!r}")
    if sentences:
        return CentralClaim(
            statement=sentences[0][:600], source=source, decided_by="deterministic",
            evidence=[sentences[0][:300]],
            note="no thesis cue found; used the opening sentence — treat as approximate")
    return CentralClaim(source=source, note="no sentences long enough to be a claim")


# ── classifying stance ───────────────────────────────────────────────────────────────
_STANCE_PROMPT = """You are classifying how a derived hypothesis relates to a paper's central claim.

PAPER'S CENTRAL CLAIM
{claim}

HYPOTHESIS
statement: {statement}
alternative: {alternative}
mechanism: {mechanism}

Classify the hypothesis's STANCE toward the central claim:
- "SUPPORTS"        — if true, it would corroborate or extend the central claim
- "NEUTRAL"         — orthogonal: it could be true or false without bearing on the claim
- "NON_SUPPORTING"  — if true, it would contradict, undercut, or offer a competing \
explanation to the central claim

Judge the RELATIONSHIP, not the quality. A non-supporting hypothesis is a valuable output, \
not a defective one — do not avoid the label.

Return ONLY a JSON object:
{{"stance": "SUPPORTS" | "NEUTRAL" | "NON_SUPPORTING", "rationale": "one sentence"}}
"""

#: Words that mark a hypothesis as pushing AGAINST the parent claim.
_CONTRA_CUES = ("contrary to", "rather than", "instead of", "does not", "no association",
                "independent of", "fails to", "cannot be explained", "alternative explanation",
                "confound", "artifact", "artefact", "rather reflects", "not driven by",
                "challenges", "contradicts", "refutes", "unrelated to")


def classify_stance(claim: CentralClaim, hyp: dict, *,
                    llm_fn: Optional[Callable[[str], str]] = None) -> Stance:
    """Where one hypothesis stands relative to the paper's claim. Never raises."""
    if not claim.known:
        return Stance(label=UNKNOWN, decided_by="none",
                      rationale="no central claim could be extracted from the paper")

    if llm_fn is not None:
        try:
            raw = llm_fn(_STANCE_PROMPT.format(
                claim=claim.statement,
                statement=hyp.get("statement", ""),
                alternative=hyp.get("alternative", ""),
                mechanism=hyp.get("mechanism", "")))
            obj = _parse_json(raw) or {}
            label = str(obj.get("stance", "")).strip().upper().replace("-", "_")
            label = {"NONSUPPORTING": NON_SUPPORTING, "CONTRADICTS": NON_SUPPORTING,
                     "SUPPORT": SUPPORTS}.get(label, label)
            if label in (SUPPORTS, NEUTRAL, NON_SUPPORTING):
                return Stance(label=label, decided_by="llm",
                              rationale=str(obj.get("rationale", ""))[:400])
        except Exception as e:
            det = _stance_deterministic(claim, hyp)
            det.rationale = f"{det.rationale} | LLM stance failed: {type(e).__name__}: {e}"
            return det
    return _stance_deterministic(claim, hyp)


def _stance_deterministic(claim: CentralClaim, hyp: dict) -> Stance:
    """Lexical-overlap fallback. Answers NEUTRAL unless the signal is unambiguous.

    Two signals, in order: an explicit contradiction cue in the hypothesis, then topical
    overlap with the claim. Overlap alone is weak evidence of agreement — it says the two are
    *about the same thing* — so it yields SUPPORTS only above a clear threshold, and NEUTRAL
    below it. Being unsure is a legitimate answer here; being confidently wrong is not.
    """
    text = " ".join([str(hyp.get("statement", "")), str(hyp.get("alternative", "")),
                     str(hyp.get("mechanism", ""))]).lower()
    hits = [c for c in _CONTRA_CUES if c in text]
    overlap = _content_overlap(claim.statement, text)
    if hits and overlap >= 0.10:
        return Stance(label=NON_SUPPORTING, decided_by="deterministic",
                      rationale=f"contradiction cue(s) {hits[:3]} on a claim-overlapping "
                                f"hypothesis (overlap {overlap:.2f})")
    if overlap >= 0.30:
        return Stance(label=SUPPORTS, decided_by="deterministic",
                      rationale=f"strong topical overlap with the central claim "
                                f"({overlap:.2f}) and no contradiction cue")
    return Stance(label=NEUTRAL, decided_by="deterministic",
                  rationale=f"insufficient signal to call it either way "
                            f"(overlap {overlap:.2f}); NEUTRAL is the conservative answer")


_STOP = {"the", "a", "an", "of", "in", "and", "or", "to", "is", "are", "was", "were", "that",
         "this", "these", "those", "for", "with", "by", "on", "as", "at", "from", "it", "its",
         "we", "our", "be", "been", "has", "have", "had", "which", "than", "then", "but",
         "not", "no", "can", "may", "show", "shows", "shown", "study", "here", "also"}


def _content_overlap(a: str, b: str) -> float:
    """Fraction of the claim's content words that appear in the hypothesis."""
    aw = {w for w in re.findall(r"[a-z][a-z0-9-]{2,}", a.lower()) if w not in _STOP}
    bw = {w for w in re.findall(r"[a-z][a-z0-9-]{2,}", b.lower()) if w not in _STOP}
    if not aw:
        return 0.0
    return len(aw & bw) / len(aw)


def _parse_json(raw: str):
    """Reuse the generator package's extractor when available (same posture as bridge.py)."""
    try:
        from onko_loop.llm import extract_json
        return extract_json(raw)
    except Exception:
        m = re.search(r"\{.*\}", raw or "", re.DOTALL)
        return json.loads(m.group(0)) if m else {}


def annotate(hyps: list[dict], claim: CentralClaim, *,
             llm_fn: Optional[Callable[[str], str]] = None) -> list[dict]:
    """Attach a `stance` block to each hypothesis dict in place, and return them.

    Written onto the hypothesis so it flows through every existing path — `hyp/hN.json`, the
    Requirements context, and the report — without a parallel data structure to keep in sync.
    """
    for h in hyps:
        h["stance"] = classify_stance(claim, h, llm_fn=llm_fn).to_dict()
    return hyps
