from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

from models.bkt import clamp_probability

HEURISTIC_DISCLOSURE = (
    "Methodology Note: The Laplace-smoothed diagnostic initialization formula "
    "P(L0_skill) = (correct_answers + 1) / (total_questions + 2) is a proposed "
    "heuristic for cold-start skill initialization and requires empirical validation "
    "on real learner datasets."
)


def laplace_diagnostic_mastery(correct_answers: int, total_questions: int) -> float:
    """
    Compute Laplace-smoothed initial skill mastery from diagnostic assessment results:
        P(L0_skill) = (correct_answers + 1) / (total_questions + 2)

    Note: This initialization formula is a proposed heuristic requiring empirical validation.
    """
    if isinstance(total_questions, bool) or not isinstance(total_questions, int) or total_questions < 0:
        raise ValueError(f"total_questions must be a non-negative integer, got {total_questions}.")
    if isinstance(correct_answers, bool) or not isinstance(correct_answers, int) or correct_answers < 0:
        raise ValueError(f"correct_answers must be a non-negative integer, got {correct_answers}.")
    if correct_answers > total_questions:
        raise ValueError(
            f"correct_answers ({correct_answers}) cannot exceed total_questions ({total_questions})."
        )
    value = (correct_answers + 1) / (total_questions + 2)
    return clamp_probability(value)


@dataclass(frozen=True)
class TopicDiagnosticSummary:
    topic: str
    correct: int
    total: int
    accuracy: float
    initial_mastery: float
    classification: str


@dataclass(frozen=True)
class DiagnosticProfile:
    total_questions: int
    total_correct: int
    overall_accuracy: float
    overall_initial_mastery: float
    topic_summaries: dict[str, TopicDiagnosticSummary]
    strengths: list[str]
    weaknesses: list[str]
    recommended_topics: list[str]
    heuristic_note: str = HEURISTIC_DISCLOSURE


def classify_mastery_level(mastery: float) -> str:
    """Classify estimated mastery into a descriptive band for diagnostic feedback."""
    if mastery >= 0.75:
        return "Strong"
    if mastery >= 0.45:
        return "Developing"
    return "Needs Focus"


def compute_diagnostic_profile(
    responses: Iterable[Mapping[str, object]],
    topics: Sequence[str],
) -> DiagnosticProfile:
    """
    Aggregate diagnostic responses by topic and build the Laplace-initialized
    mastery profile, identifying strengths, weaknesses, and recommended focus topics.
    """
    counts: dict[str, dict[str, int]] = {t: {"correct": 0, "total": 0} for t in topics}
    for resp in responses:
        topic = str(resp["topic"])
        if topic not in counts:
            counts[topic] = {"correct": 0, "total": 0}
        counts[topic]["total"] += 1
        counts[topic]["correct"] += 1 if bool(int(resp["is_correct"])) else 0

    topic_summaries: dict[str, TopicDiagnosticSummary] = {}
    total_q = 0
    total_c = 0

    for topic in topics:
        c = counts[topic]["correct"]
        t = counts[topic]["total"]
        total_q += t
        total_c += c
        acc = (c / t) if t > 0 else 0.0
        init_m = laplace_diagnostic_mastery(c, t)
        topic_summaries[topic] = TopicDiagnosticSummary(
            topic=topic,
            correct=c,
            total=t,
            accuracy=acc,
            initial_mastery=init_m,
            classification=classify_mastery_level(init_m),
        )

    ordered = sorted(
        topic_summaries.values(),
        key=lambda s: (s.initial_mastery, s.accuracy, s.topic),
    )
    weaknesses = [s.topic for s in ordered if s.initial_mastery < 0.60]
    if not weaknesses and ordered:
        weaknesses = [ordered[0].topic]

    strengths = [s.topic for s in reversed(ordered) if s.initial_mastery >= 0.75]
    if not strengths and ordered:
        strengths = [ordered[-1].topic]

    recommended_topics = [s.topic for s in ordered[:2]]

    overall_acc = (total_c / total_q) if total_q > 0 else 0.0
    overall_m = (
        sum(s.initial_mastery for s in topic_summaries.values()) / len(topic_summaries)
        if topic_summaries
        else 0.0
    )

    return DiagnosticProfile(
        total_questions=total_q,
        total_correct=total_c,
        overall_accuracy=overall_acc,
        overall_initial_mastery=overall_m,
        topic_summaries=topic_summaries,
        strengths=strengths,
        weaknesses=weaknesses,
        recommended_topics=recommended_topics,
    )
