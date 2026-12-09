from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

POLICY_DISTINCTION_NOTE = (
    "Policy Note: Difficulty selection and topic prioritization use a deterministic "
    "rule-based pedagogical policy layered on top of the probabilistic BKT mastery estimates."
)


@dataclass(frozen=True)
class DifficultyPolicy:
    """
    Configurable rule-based difficulty thresholds:
    - mastery < easy_threshold -> Easy
    - easy_threshold <= mastery < medium_threshold -> Medium
    - mastery >= medium_threshold -> Hard
    """

    easy_threshold: float = 0.40
    medium_threshold: float = 0.75

    def __post_init__(self) -> None:
        if not (0.0 <= self.easy_threshold <= self.medium_threshold <= 1.0):
            raise ValueError(
                f"Thresholds must satisfy 0 <= easy <= medium <= 1, got {self.easy_threshold}, {self.medium_threshold}."
            )

    def select_difficulty(self, mastery: float) -> str:
        if mastery < self.easy_threshold:
            return "Easy"
        if mastery < self.medium_threshold:
            return "Medium"
        return "Hard"


@dataclass(frozen=True)
class RecommendationResult:
    question: dict[str, object]
    target_topic: str
    target_difficulty: str
    selected_topic: str
    selected_difficulty: str
    topic_mastery: float
    reason: str
    is_review_fallback: bool
    exhaustion_note: str | None = None


def _difficulty_fallback_order(target: str) -> list[str]:
    if target == "Easy":
        return ["Easy", "Medium", "Hard"]
    if target == "Medium":
        return ["Medium", "Easy", "Hard"]
    return ["Hard", "Medium", "Easy"]


def recommend_next_question(
    skill_masteries: Mapping[str, float],
    practice_questions: Sequence[Mapping[str, object]],
    recent_question_ids: Sequence[str] | set[str] = (),
    attempted_question_ids: set[str] | None = None,
    policy: DifficultyPolicy | None = None,
    topic_order: Sequence[str] | None = None,
) -> RecommendationResult:
    """
    Recommend the next personalized practice question by:
    1. Identifying the student's weakest programming topic from BKT mastery.
    2. Mapping mastery to target difficulty using the rule-based DifficultyPolicy.
    3. Avoiding recently attempted and already attempted questions when possible.
    4. Falling back gracefully when a topic/difficulty bucket or entire bank is exhausted.
    """
    if not practice_questions:
        raise ValueError("Practice question bank is empty.")
    if not skill_masteries:
        raise ValueError("skill_masteries cannot be empty.")

    cfg = policy if policy is not None else DifficultyPolicy()
    recent_set = set(recent_question_ids)
    attempted_set = set(attempted_question_ids) if attempted_question_ids is not None else set(recent_set)

    order_index = {t: idx for idx, t in enumerate(topic_order)} if topic_order else {}

    sorted_topics = sorted(
        skill_masteries.keys(),
        key=lambda t: (float(skill_masteries[t]), order_index.get(t, 999), t),
    )

    weakest_topic = sorted_topics[0]
    weakest_mastery = float(skill_masteries[weakest_topic])
    target_diff = cfg.select_difficulty(weakest_mastery)
    pct = round(weakest_mastery * 100)

    def _pick(
        topic: str | None,
        diff: str | None,
        exclude_ids: set[str],
    ) -> dict[str, object] | None:
        for q in practice_questions:
            if topic is not None and q["topic"] != topic:
                continue
            if diff is not None and q["difficulty"] != diff:
                continue
            if str(q["question_id"]) in exclude_ids:
                continue
            return dict(q)
        return None

    # Tier 1: Ideal weakest topic + target difficulty + completely unattempted
    picked = _pick(weakest_topic, target_diff, attempted_set)
    if picked is not None:
        return RecommendationResult(
            question=picked,
            target_topic=weakest_topic,
            target_difficulty=target_diff,
            selected_topic=weakest_topic,
            selected_difficulty=target_diff,
            topic_mastery=weakest_mastery,
            reason=(
                f"This question is recommended because your estimated mastery in "
                f"{weakest_topic} is {pct}%, which maps to {target_diff} difficulty."
            ),
            is_review_fallback=False,
        )

    # Tier 2: Weakest topic + closest alternative difficulty + completely unattempted
    for alt_diff in _difficulty_fallback_order(target_diff):
        if alt_diff == target_diff:
            continue
        picked = _pick(weakest_topic, alt_diff, attempted_set)
        if picked is not None:
            return RecommendationResult(
                question=picked,
                target_topic=weakest_topic,
                target_difficulty=target_diff,
                selected_topic=weakest_topic,
                selected_difficulty=alt_diff,
                topic_mastery=weakest_mastery,
                reason=(
                    f"This question is recommended because your estimated mastery in "
                    f"{weakest_topic} is {pct}%. Unattempted {target_diff} questions for "
                    f"{weakest_topic} were exhausted, so an unattempted {alt_diff} question was selected."
                ),
                is_review_fallback=False,
                exhaustion_note=f"All unattempted {target_diff} questions in {weakest_topic} have been completed.",
            )

    # Tier 3: Next-weakest topics + their target difficulty (or any unattempted difficulty)
    for next_topic in sorted_topics[1:]:
        next_m = float(skill_masteries[next_topic])
        next_target = cfg.select_difficulty(next_m)
        for alt_diff in _difficulty_fallback_order(next_target):
            picked = _pick(next_topic, alt_diff, attempted_set)
            if picked is not None:
                return RecommendationResult(
                    question=picked,
                    target_topic=weakest_topic,
                    target_difficulty=target_diff,
                    selected_topic=next_topic,
                    selected_difficulty=alt_diff,
                    topic_mastery=next_m,
                    reason=(
                        f"All unattempted questions in {weakest_topic} ({pct}% mastery) are completed, "
                        f"so this {alt_diff} question targets your next-weakest topic, {next_topic} "
                        f"({round(next_m * 100)}% mastery)."
                    ),
                    is_review_fallback=False,
                    exhaustion_note=f"All unattempted practice questions in {weakest_topic} have been completed.",
                )

    # Tier 4: Entire unattempted bank exhausted -> review mode avoiding recent questions
    for alt_diff in _difficulty_fallback_order(target_diff):
        picked = _pick(weakest_topic, alt_diff, recent_set)
        if picked is not None:
            return RecommendationResult(
                question=picked,
                target_topic=weakest_topic,
                target_difficulty=target_diff,
                selected_topic=weakest_topic,
                selected_difficulty=alt_diff,
                topic_mastery=weakest_mastery,
                reason=(
                    f"You have attempted all practice questions in the bank. This {alt_diff} "
                    f"review question in {weakest_topic} ({pct}% mastery) was selected while "
                    f"avoiding your most recent attempts."
                ),
                is_review_fallback=True,
                exhaustion_note="Full practice question bank completed; serving spaced review questions.",
            )

    # Tier 5: Absolute fallback (e.g. very small bank where all questions are in recent_set)
    picked = _pick(weakest_topic, None, set()) or dict(practice_questions[0])
    sel_topic = str(picked["topic"])
    sel_diff = str(picked["difficulty"])
    sel_m = float(skill_masteries.get(sel_topic, weakest_mastery))
    return RecommendationResult(
        question=picked,
        target_topic=weakest_topic,
        target_difficulty=target_diff,
        selected_topic=sel_topic,
        selected_difficulty=sel_diff,
        topic_mastery=sel_m,
        reason=(
            f"All practice questions were recently attempted. Serving a review question in "
            f"{sel_topic} ({round(sel_m * 100)}% mastery)."
        ),
        is_review_fallback=True,
        exhaustion_note="All practice questions were recently attempted; serving review question.",
    )
