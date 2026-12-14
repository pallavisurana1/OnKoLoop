"""Human review templates and Bradley-Terry preference analysis."""
from __future__ import annotations

import csv
import math
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


HUMAN_RATING_METRICS = (
    "biological_plausibility",
    "novelty",
    "testability",
    "evidence_strength",
    "clinical_relevance",
    "overall_priority",
)
RATING_SCALE = "1=very low, 2=low, 3=moderate, 4=high, 5=very high"


def _hypothesis_rows(
    hypotheses: Iterable[Mapping[str, Any] | str],
) -> list[dict[str, str]]:
    rows = []
    seen: set[str] = set()
    for index, hypothesis in enumerate(hypotheses, start=1):
        if isinstance(hypothesis, str):
            hypothesis_id, statement = f"H{index}", hypothesis
        elif isinstance(hypothesis, Mapping):
            hypothesis_id = str(
                hypothesis.get("id") or hypothesis.get("hypothesis_id") or f"H{index}"
            )
            statement = str(
                hypothesis.get("statement")
                or hypothesis.get("hypothesis")
                or hypothesis.get("text")
                or ""
            )
        else:
            raise TypeError("Each hypothesis must be a mapping or a text string.")
        if not statement.strip():
            raise ValueError(f"Hypothesis {hypothesis_id!r} has no statement.")
        if not hypothesis_id.strip() or hypothesis_id in seen:
            raise ValueError(f"Hypothesis IDs must be non-empty and unique: {hypothesis_id!r}.")
        seen.add(hypothesis_id)
        rows.append({"hypothesis_id": hypothesis_id, "statement": statement.strip()})
    if not rows:
        raise ValueError("Provide at least one hypothesis for human review.")
    return rows


def create_human_review_template(
    hypotheses: Iterable[Mapping[str, Any] | str],
    out_dir: str | Path,
    *,
    pairwise_criteria: Sequence[str] = ("overall_priority",),
) -> dict[str, str | int]:
    """Write blank human metric ratings and pairwise comparison CSV templates.

    All human-entered metric fields are intentionally blank; no machine score is
    copied into the review form.
    """
    rows = _hypothesis_rows(hypotheses)
    criteria = tuple(dict.fromkeys(str(value).strip() for value in pairwise_criteria))
    if not criteria or any(not value for value in criteria):
        raise ValueError("pairwise_criteria must contain non-empty criterion names.")
    output = Path(out_dir)
    output.mkdir(parents=True, exist_ok=True)
    ratings_path = output / "hypothesis_ratings.csv"
    comparisons_path = output / "pairwise_comparisons.csv"

    with ratings_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "reviewer_id", "hypothesis_id", "statement",
                *HUMAN_RATING_METRICS, "reviewer_confidence", "comments",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({
                "reviewer_id": "",
                **row,
                **{metric: "" for metric in HUMAN_RATING_METRICS},
                "reviewer_confidence": "",
                "comments": "",
            })

    with comparisons_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "reviewer_id", "criterion", "hypothesis_a_id",
                "hypothesis_b_id", "winner_id", "confidence", "rationale",
            ],
        )
        writer.writeheader()
        for criterion in criteria:
            for index, first in enumerate(rows):
                for second in rows[index + 1:]:
                    writer.writerow({
                        "reviewer_id": "",
                        "criterion": criterion,
                        "hypothesis_a_id": first["hypothesis_id"],
                        "hypothesis_b_id": second["hypothesis_id"],
                        "winner_id": "",
                        "confidence": "",
                        "rationale": "",
                    })
    return {
        "hypothesis_count": len(rows),
        "pairwise_rows": len(rows) * (len(rows) - 1) // 2 * len(criteria),
        "ratings_csv": str(ratings_path),
        "comparisons_csv": str(comparisons_path),
        "rating_scale": RATING_SCALE,
    }


def _read_records(
    values: str | Path | Iterable[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    if isinstance(values, (str, Path)):
        with Path(values).open(newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))
    return [dict(row) for row in values]


def summarize_human_ratings(
    ratings: str | Path | Iterable[Mapping[str, Any]],
) -> dict[str, Any]:
    """Validate completed 1–5 ratings and report human-only metric averages."""
    records = _read_records(ratings)
    per_metric: dict[str, list[float]] = defaultdict(list)
    hypothesis_ids: set[str] = set()
    for row_number, row in enumerate(records, start=2):
        hypothesis_id = str(row.get("hypothesis_id", "")).strip()
        if not hypothesis_id:
            raise ValueError(f"Missing hypothesis_id on ratings row {row_number}.")
        hypothesis_ids.add(hypothesis_id)
        for metric in HUMAN_RATING_METRICS:
            value = row.get(metric)
            if value is None or str(value).strip() == "":
                continue
            try:
                score = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{metric} must be a number from 1 to 5 on row {row_number}.") from exc
            if not math.isfinite(score) or not 1 <= score <= 5:
                raise ValueError(f"{metric} must be from 1 to 5 on row {row_number}.")
            per_metric[metric].append(score)

    means = {
        metric: sum(scores) / len(scores) if scores else None
        for metric, scores in per_metric.items()
    }
    means = {metric: means.get(metric) for metric in HUMAN_RATING_METRICS}
    observed = [value for value in means.values() if value is not None]
    return {
        "n_hypotheses_rated": len(hypothesis_ids),
        "n_rating_rows": len(records),
        "n_completed_metric_cells": sum(len(values) for values in per_metric.values()),
        "metric_means": means,
        "human_assessment_score": sum(observed) / len(observed) if observed else None,
        "human_assessment_scale": RATING_SCALE,
    }


def fit_bradley_terry(
    comparisons: str | Path | Iterable[Mapping[str, Any]],
    *,
    criterion: str | None = None,
    regularization: float = 1e-6,
) -> dict[str, Any]:
    """Fit a Bradley-Terry model to human pairwise hypothesis preferences.

    A ``winner_id`` must equal one of the two hypothesis IDs or ``tie``. Ties
    contribute half a win to each hypothesis. The likelihood-ratio p-value
    tests the equal-strength null across the compared hypotheses.
    """
    if isinstance(regularization, bool) or not isinstance(regularization, (int, float)):
        raise ValueError("regularization must be a non-negative number.")
    if not math.isfinite(float(regularization)) or regularization < 0:
        raise ValueError("regularization must be a non-negative finite number.")
    records = _read_records(comparisons)
    selected = [
        row for row in records
        if criterion is None or str(row.get("criterion", "")).strip() == criterion
    ]
    if not selected:
        raise ValueError("No completed pairwise comparisons match the selected criterion.")

    ids: set[str] = set()
    comparisons_parsed: list[tuple[str, str, str]] = []
    graph: dict[str, set[str]] = defaultdict(set)
    for row_number, row in enumerate(selected, start=2):
        first = str(row.get("hypothesis_a_id", "")).strip()
        second = str(row.get("hypothesis_b_id", "")).strip()
        winner = str(row.get("winner_id", "")).strip()
        if not first or not second or first == second:
            raise ValueError(f"Invalid hypothesis pair on comparison row {row_number}.")
        if winner not in {first, second, "tie"}:
            raise ValueError(
                f"winner_id must be {first!r}, {second!r}, or 'tie' on row {row_number}."
            )
        ids.update((first, second))
        graph[first].add(second)
        graph[second].add(first)
        comparisons_parsed.append((first, second, winner))
    ordered_ids = sorted(ids)
    if len(ordered_ids) < 2:
        raise ValueError("At least two distinct hypotheses are required.")
    reached = set()
    pending = deque([ordered_ids[0]])
    while pending:
        current = pending.popleft()
        if current in reached:
            continue
        reached.add(current)
        pending.extend(graph[current] - reached)
    if reached != ids:
        raise ValueError("The pairwise comparison graph must be connected.")

    try:
        import numpy as np
        from scipy.optimize import minimize
        from scipy.stats import chi2
    except ImportError as exc:
        raise ImportError(
            "Bradley-Terry fitting requires SciPy. Install with `pip install 'onkoloop[eval]'`."
        ) from exc

    index = {hypothesis_id: i for i, hypothesis_id in enumerate(ordered_ids)}
    pairs = [(index[first], index[second], winner) for first, second, winner in comparisons_parsed]
    n = len(ordered_ids)

    def log_likelihood(parameters: Any) -> float:
        theta = np.concatenate((parameters, [-float(np.sum(parameters))]))
        value = 0.0
        for first, second, winner in pairs:
            log_denom = np.logaddexp(theta[first], theta[second])
            if winner == "tie":
                value += 0.5 * (theta[first] + theta[second]) - log_denom
            else:
                winner_index = index[winner]
                value += theta[winner_index] - log_denom
        return float(value)

    def objective(parameters: Any) -> tuple[float, Any]:
        theta = np.concatenate((parameters, [-float(np.sum(parameters))]))
        gradient = np.zeros(n, dtype=float)
        value = 0.0
        for first, second, winner in pairs:
            difference = theta[first] - theta[second]
            probability_first = 1.0 / (1.0 + math.exp(-max(-700.0, min(700.0, difference))))
            observed_first = 0.5 if winner == "tie" else float(index[winner] == first)
            value += observed_first * theta[first] + (1 - observed_first) * theta[second]
            value -= float(np.logaddexp(theta[first], theta[second]))
            residual = observed_first - probability_first
            gradient[first] += residual
            gradient[second] -= residual
        value -= 0.5 * float(regularization) * float(np.dot(theta, theta))
        gradient -= float(regularization) * theta
        reduced_gradient = gradient[:-1] - gradient[-1]
        return -value, -reduced_gradient

    fit = minimize(
        objective,
        np.zeros(n - 1, dtype=float),
        jac=True,
        method="L-BFGS-B",
    )
    parameters = np.concatenate((fit.x, [-float(np.sum(fit.x))]))
    fitted_ll = log_likelihood(fit.x)
    null_ll = -len(pairs) * math.log(2.0)
    statistic = max(0.0, 2.0 * (fitted_ll - null_ll))
    p_value = float(chi2.sf(statistic, df=n - 1))
    weights = np.exp(parameters - float(np.max(parameters)))
    weights /= float(np.sum(weights))
    ranking = [
        {
            "hypothesis_id": hypothesis_id,
            "log_strength": float(parameters[index[hypothesis_id]]),
            "strength": float(weights[index[hypothesis_id]]),
            "normalized_strength": float(weights[index[hypothesis_id]]),
        }
        for hypothesis_id in ordered_ids
    ]
    ranking.sort(key=lambda item: (-item["log_strength"], item["hypothesis_id"]))
    return {
        "model": "Bradley-Terry",
        "criterion": criterion,
        "n_hypotheses": n,
        "n_comparisons": len(pairs),
        "ranking": ranking,
        "equal_strength_likelihood_ratio": {
            "statistic": statistic,
            "degrees_of_freedom": n - 1,
            "p_value": p_value,
        },
        "converged": bool(fit.success),
        "optimizer_message": str(fit.message),
        "interpretation_note": (
            "The likelihood-ratio test compares pairwise preference strengths with an "
            "equal-strength null; it measures the submitted human preferences, not biological truth. "
            "Ties are approximated as half a win per hypothesis."
        ),
    }
