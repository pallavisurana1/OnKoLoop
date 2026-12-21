"""P-Bench task loading and answer-key evaluation.

Tasks are fetched on demand from the public Hugging Face dataset repository and
cached locally. Answer keys are only loaded after the predictor has returned.
"""
from __future__ import annotations

import json
import math
import re
import tempfile
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence
from urllib.parse import quote

import pandas as pd
import requests


PBENCH_REPO_ID = "May2222/P-Bench"
PBENCH_REVISION = "402205db5904b45b3f1f0aca895980f712fd61d3"
_HF_BASE = f"https://huggingface.co/datasets/{PBENCH_REPO_ID}"
_SAFE_SEGMENT = re.compile(r"^[A-Za-z0-9._-]+$")
_SAFE_REVISION = re.compile(r"^[A-Za-z0-9._-]+$")


@dataclass(frozen=True)
class PBenchTaskRef:
    """Public task metadata; contains no data or reference answer."""

    task_id: str
    category: str
    source_domain: str
    difficulty: str


@dataclass(frozen=True)
class PBenchTask:
    """Inputs exposed to an analysis adapter. Reference labels are excluded."""

    task_id: str
    category: str
    source_domain: str
    difficulty: str
    question: str
    data: pd.DataFrame
    revision: str


def _validate_revision(revision: str) -> str:
    if (
        not isinstance(revision, str)
        or revision in {".", ".."}
        or not _SAFE_REVISION.fullmatch(revision)
    ):
        raise ValueError("revision must contain only letters, numbers, '.', '_' or '-'.")
    return revision


def _validate_task_id(task_id: str) -> tuple[str, str]:
    if not isinstance(task_id, str):
        raise ValueError("task_id must be a category/task-name path.")
    parts = task_id.split("/")
    if len(parts) != 2 or any(
        part in {".", ".."} or not _SAFE_SEGMENT.fullmatch(part) for part in parts
    ):
        raise ValueError("task_id must be a safe category/task-name path.")
    return parts[0], parts[1]


def _cache_root(cache_dir: str | Path | None, revision: str) -> Path:
    root = Path(cache_dir).expanduser() if cache_dir is not None else (
        Path.home() / ".cache" / "onkoloop" / "pbench"
    )
    return root / revision


def _fetch_text(
    relative_path: str,
    *,
    revision: str,
    cache_dir: str | Path | None,
    timeout: float,
) -> str:
    root = _cache_root(cache_dir, revision)
    target = root.joinpath(*relative_path.split("/"))
    if target.is_file():
        return target.read_text(encoding="utf-8")

    url = f"{_HF_BASE}/raw/{quote(revision, safe='')}/{quote(relative_path, safe='/')}"
    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    text = response.content.decode("utf-8")

    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=target.parent, delete=False
    ) as temporary:
        temporary.write(text)
        temporary_path = Path(temporary.name)
    temporary_path.replace(target)
    return text


def list_pbench_tasks(
    *,
    categories: Sequence[str] | None = None,
    source_domains: Sequence[str] | None = None,
    difficulty: str | None = None,
    revision: str = PBENCH_REVISION,
    cache_dir: str | Path | None = None,
    timeout: float = 30,
) -> list[PBenchTaskRef]:
    """List filtered tasks without downloading their datasets or answer keys.

    ``source_domains`` refers to the source prefixes used by P-Bench (for
    example ``biodsa``, ``dfeep`` or ``medical_bio``), not a clinical domain.
    """
    revision = _validate_revision(revision)
    if difficulty is not None and difficulty not in {"Easy", "Hard"}:
        raise ValueError("difficulty must be 'Easy', 'Hard', or None.")
    if isinstance(categories, str):
        categories = [categories]
    if isinstance(source_domains, str):
        source_domains = [source_domains]

    tree_url = (
        f"https://huggingface.co/api/datasets/{PBENCH_REPO_ID}/tree/"
        f"{quote(revision, safe='')}/tasks?recursive=true&expand=false"
    )
    tree_response = requests.get(tree_url, timeout=timeout)
    tree_response.raise_for_status()
    tree = tree_response.json()
    splits = json.loads(_fetch_text(
        "splits.json", revision=revision, cache_dir=cache_dir, timeout=timeout
    ))
    category_filter = set(categories) if categories is not None else None
    source_filter = set(source_domains) if source_domains is not None else None
    results: list[PBenchTaskRef] = []
    for item in tree:
        if item.get("type") != "directory":
            continue
        path = item.get("path", "")
        if not path.startswith("tasks/"):
            continue
        task_id = path.removeprefix("tasks/")
        try:
            category, name = _validate_task_id(task_id)
        except ValueError:
            continue
        source_domain = name.split("__", 1)[0]
        task_difficulty = splits.get(task_id)
        if task_difficulty not in {"Easy", "Hard"}:
            continue
        if category_filter is not None and category not in category_filter:
            continue
        if source_filter is not None and source_domain not in source_filter:
            continue
        if difficulty is not None and task_difficulty != difficulty:
            continue
        results.append(PBenchTaskRef(task_id, category, source_domain, task_difficulty))
    return sorted(results, key=lambda ref: ref.task_id)


def load_pbench_task(
    task_id: str,
    *,
    revision: str = PBENCH_REVISION,
    cache_dir: str | Path | None = None,
    timeout: float = 30,
) -> PBenchTask:
    """Download one question and CSV; reference answer is deliberately omitted."""
    revision = _validate_revision(revision)
    category, name = _validate_task_id(task_id)
    full_id = f"{category}/{name}"
    question_path = f"tasks/{full_id}/question.txt"
    data_path = f"tasks/{full_id}/dataset.csv"
    question = _fetch_text(
        question_path, revision=revision, cache_dir=cache_dir, timeout=timeout
    )
    csv_text = _fetch_text(
        data_path, revision=revision, cache_dir=cache_dir, timeout=timeout
    )
    splits = json.loads(_fetch_text(
        "splits.json", revision=revision, cache_dir=cache_dir, timeout=timeout
    ))
    data = pd.read_csv(StringIO(csv_text))
    return PBenchTask(
        task_id=full_id,
        category=category,
        source_domain=name.split("__", 1)[0],
        difficulty=splits.get(full_id, "Unknown"),
        question=question,
        data=data,
        revision=revision,
    )


def _load_answer_key(
    task_id: str,
    *,
    revision: str,
    cache_dir: str | Path | None,
    timeout: float,
) -> dict[str, Any]:
    category, name = _validate_task_id(task_id)
    text = _fetch_text(
        f"tasks/{category}/{name}/answer_key.json",
        revision=revision,
        cache_dir=cache_dir,
        timeout=timeout,
    )
    payload = json.loads(text)
    if payload.get("decision") not in {"reject", "fail_to_reject"}:
        raise ValueError(f"Unexpected P-Bench decision label in {task_id}.")
    p_value = payload.get("p_value")
    if isinstance(p_value, bool) or not isinstance(p_value, (int, float)):
        raise ValueError(f"Unexpected P-Bench p-value in {task_id}.")
    if not math.isfinite(float(p_value)) or not 0 <= float(p_value) <= 1:
        raise ValueError(f"Out-of-range P-Bench p-value in {task_id}.")
    return {"p_value": float(p_value), "decision": payload["decision"]}


def evaluate_pbench(
    predictor: Callable[[PBenchTask], Mapping[str, Any]],
    *,
    task_ids: Iterable[str] | None = None,
    categories: Sequence[str] | None = None,
    source_domains: Sequence[str] | None = None,
    difficulty: str | None = None,
    limit: int | None = None,
    alpha: float = 0.05,
    revision: str = PBENCH_REVISION,
    cache_dir: str | Path | None = None,
    timeout: float = 30,
) -> dict[str, Any]:
    """Run a predictor on P-Bench inputs and compare predictions to its key.

    The predictor receives the research question and table only. Errors are
    recorded per task, while download, answer-key, and invalid-result errors
    remain visible to the caller.
    """
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not 0 < alpha < 1:
        raise ValueError("alpha must be a number strictly between 0 and 1.")
    if limit is not None and (
        isinstance(limit, bool) or not isinstance(limit, int) or limit < 1
    ):
        raise ValueError("limit must be a positive integer or None.")
    revision = _validate_revision(revision)

    refs: list[PBenchTaskRef] | None = None
    if task_ids is None:
        refs = list_pbench_tasks(
            categories=categories,
            source_domains=source_domains,
            difficulty=difficulty,
            revision=revision,
            cache_dir=cache_dir,
            timeout=timeout,
        )
        selected_ids = [ref.task_id for ref in refs]
    else:
        selected_ids = [task_ids] if isinstance(task_ids, str) else list(task_ids)
        for task_id in selected_ids:
            _validate_task_id(task_id)
    if limit is not None:
        selected_ids = selected_ids[:limit]
    ref_by_id = {ref.task_id: ref for ref in refs or []}

    rows: list[dict[str, Any]] = []
    for task_id in selected_ids:
        task = load_pbench_task(
            task_id, revision=revision, cache_dir=cache_dir, timeout=timeout
        )
        ref = ref_by_id.get(task_id)
        if ref is not None and task.difficulty != ref.difficulty:
            task = PBenchTask(
                task_id=task.task_id,
                category=task.category,
                source_domain=task.source_domain,
                difficulty=ref.difficulty,
                question=task.question,
                data=task.data,
                revision=task.revision,
            )
        try:
            prediction = predictor(task)
            if not isinstance(prediction, Mapping):
                raise TypeError("predictor must return a mapping.")
            p_value = prediction.get("p_value")
            if isinstance(p_value, bool) or not isinstance(p_value, (int, float)):
                raise ValueError("prediction must include a numeric p_value.")
            p_value = float(p_value)
            if not math.isfinite(p_value) or not 0 <= p_value <= 1:
                raise ValueError("predicted p_value must be finite and between 0 and 1.")
            decision = prediction.get(
                "decision", "reject" if p_value < alpha else "fail_to_reject"
            )
            if decision not in {"reject", "fail_to_reject"}:
                raise ValueError("decision must be 'reject' or 'fail_to_reject'.")
        except Exception as exc:
            rows.append({
                "task_id": task_id,
                "category": task.category,
                "source_domain": task.source_domain,
                "difficulty": task.difficulty,
                "predicted_p_value": None,
                "reference_p_value": None,
                "absolute_p_value_error": None,
                "predicted_decision": None,
                "reference_decision": None,
                "decision_correct": False,
                "error": f"{type(exc).__name__}: {exc}",
            })
            continue
        answer = _load_answer_key(
            task_id, revision=revision, cache_dir=cache_dir, timeout=timeout
        )
        rows.append({
            "task_id": task_id,
            "category": task.category,
            "source_domain": task.source_domain,
            "difficulty": task.difficulty,
            "predicted_p_value": p_value,
            "reference_p_value": answer["p_value"],
            "absolute_p_value_error": abs(p_value - answer["p_value"]),
            "predicted_decision": decision,
            "reference_decision": answer["decision"],
            "decision_correct": decision == answer["decision"],
            "error": None,
        })

    completed = [row for row in rows if row["error"] is None]
    correct = sum(row["decision_correct"] for row in completed)
    summary = {
        "benchmark": PBENCH_REPO_ID,
        "revision": revision,
        "alpha": float(alpha),
        "n_tasks": len(rows),
        "n_completed": len(completed),
        "n_errors": len(rows) - len(completed),
        "decision_accuracy": correct / len(completed) if completed else None,
        "decision_correct": correct,
        "mean_absolute_p_value_error": (
            sum(row["absolute_p_value_error"] for row in completed) / len(completed)
            if completed else None
        ),
        "results": rows,
        "measurement_note": (
            "Scores p-value and reject/fail-to-reject agreement with P-Bench keys; "
            "does not score method selection or establish biological validity."
        ),
    }
    return summary
