from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

PFA_MODEL_LABEL = "Model F: Performance Factors Analysis (PFA)"


def compute_pfa_counts_from_sequence(
    skills: Sequence[str],
    observations: Sequence[int],
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute strictly pre-observation cumulative (successes, failures) per skill
    along a chronological interaction sequence.
    At step t, counts reflect ONLY indices [0, ..., t - 1] for `skills[t]`.
    """
    if len(skills) != len(observations):
        raise ValueError("skills and observations must have identical length.")

    n = len(observations)
    prev_succ = np.zeros(n, dtype=float)
    prev_fail = np.zeros(n, dtype=float)
    running_succ: dict[str, int] = {}
    running_fail: dict[str, int] = {}

    for t in range(n):
        sk = str(skills[t])
        s_cnt = running_succ.get(sk, 0)
        f_cnt = running_fail.get(sk, 0)
        prev_succ[t] = float(s_cnt)
        prev_fail[t] = float(f_cnt)

        obs = 1 if bool(int(observations[t])) else 0
        if obs == 1:
            running_succ[sk] = s_cnt + 1
        else:
            running_fail[sk] = f_cnt + 1

    return prev_succ, prev_fail


def build_pfa_feature_dataframe(
    df: pd.DataFrame,
    sequence_scope: str = "student_skill",
) -> pd.DataFrame:
    """
    Construct leak-free PFA interaction table with `prev_successes` and `prev_failures`.
    - sequence_scope='student_skill': independent (student_id, skill) sequences (controlled BKT parity).
    - sequence_scope='student_global': full student chronological history ordered by `global_student_seq`.
    """
    if df.empty:
        out = df.copy()
        out["prev_successes"] = pd.Series(dtype=float)
        out["prev_failures"] = pd.Series(dtype=float)
        return out

    if sequence_scope == "student_skill":
        ordered = df.sort_values(["student_id", "skill", "sequence_index"], kind="mergesort").copy()
        group_cols = ["student_id", "skill"]
    elif sequence_scope == "student_global":
        order_col = "global_student_seq" if "global_student_seq" in df.columns else "sequence_index"
        ordered = df.sort_values(["student_id", order_col], kind="mergesort").copy()
        group_cols = ["student_id"]
    else:
        raise ValueError(f"Unsupported sequence_scope '{sequence_scope}'.")

    succ_arr = np.zeros(len(ordered), dtype=float)
    fail_arr = np.zeros(len(ordered), dtype=float)

    pos = 0
    for _, grp in ordered.groupby(group_cols, sort=False):
        m = len(grp)
        s_vec, f_vec = compute_pfa_counts_from_sequence(
            grp["skill"].astype(str).tolist(),
            grp["correct"].astype(int).tolist(),
        )
        succ_arr[pos : pos + m] = s_vec
        fail_arr[pos : pos + m] = f_vec
        pos += m

    ordered["prev_successes"] = succ_arr
    ordered["prev_failures"] = fail_arr
    return ordered.reset_index(drop=True)


class PFAModel:
    """
    Performance Factors Analysis (PFA) via L2-regularized logistic regression:
        logit(P(correct)) = beta_skill + gamma_skill * successes + rho_skill * failures
    Uses a shared global intercept and (gamma, rho) alongside skill-specific offsets
    so unseen skill categories fall back cleanly to the learned global parameters.
    """

    def __init__(
        self,
        c_reg: float = 1.0,
        max_iter: int = 1000,
        random_state: int = 42,
    ) -> None:
        if c_reg <= 0:
            raise ValueError(f"c_reg must be positive, got {c_reg}.")
        self.c_reg = float(c_reg)
        self.max_iter = int(max_iter)
        self.random_state = int(random_state)

        self.skills_: list[str] = []
        self._skill_to_idx: dict[str, int] = {}
        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0.0
        self.unseen_skill_count_: int = 0
        self.is_fitted_: bool = False

    def _build_design_matrix(
        self,
        skills: Sequence[str],
        prev_successes: Sequence[float],
        prev_failures: Sequence[float],
        track_unseen: bool = False,
    ) -> np.ndarray:
        n = len(skills)
        k = len(self.skills_)
        # Columns: [global_succ, global_fail, skill_onehot(k), skill_succ(k), skill_fail(k)]
        X = np.zeros((n, 2 + 3 * k), dtype=float)
        succ = np.asarray(prev_successes, dtype=float)
        fail = np.asarray(prev_failures, dtype=float)
        X[:, 0] = succ
        X[:, 1] = fail

        for i, sk in enumerate(skills):
            idx = self._skill_to_idx.get(str(sk))
            if idx is None:
                if track_unseen:
                    self.unseen_skill_count_ += 1
                continue
            X[i, 2 + idx] = 1.0
            X[i, 2 + k + idx] = succ[i]
            X[i, 2 + 2 * k + idx] = fail[i]
        return X

    def fit(self, feature_df: pd.DataFrame) -> "PFAModel":
        """Fit regularized PFA logistic regression on pre-computed feature DataFrame."""
        if feature_df.empty:
            raise ValueError("Cannot fit PFAModel on empty DataFrame.")
        for col in ("skill", "correct", "prev_successes", "prev_failures"):
            if col not in feature_df.columns:
                raise ValueError(f"Missing required column '{col}' for PFAModel.fit.")

        self.skills_ = sorted(feature_df["skill"].astype(str).unique().tolist())
        self._skill_to_idx = {sk: idx for idx, sk in enumerate(self.skills_)}
        self.unseen_skill_count_ = 0

        X = self._build_design_matrix(
            feature_df["skill"].astype(str).tolist(),
            feature_df["prev_successes"].to_numpy(dtype=float),
            feature_df["prev_failures"].to_numpy(dtype=float),
            track_unseen=False,
        )
        y = feature_df["correct"].astype(int).to_numpy()

        clf = LogisticRegression(
            C=self.c_reg,
            max_iter=self.max_iter,
            random_state=self.random_state,
            solver="lbfgs",
        )
        clf.fit(X, y)
        self.coef_ = clf.coef_.ravel().astype(float).copy()
        self.intercept_ = float(clf.intercept_[0])
        self.is_fitted_ = True
        return self

    def predict_proba(self, feature_df: pd.DataFrame) -> np.ndarray:
        """Predict P(correct) in [1e-6, 1 - 1e-6] before observing current target outcomes."""
        if not self.is_fitted_ or self.coef_ is None:
            raise RuntimeError("PFAModel must be fitted before calling predict_proba.")
        if feature_df.empty:
            return np.zeros(0, dtype=float)

        X = self._build_design_matrix(
            feature_df["skill"].astype(str).tolist(),
            feature_df["prev_successes"].to_numpy(dtype=float),
            feature_df["prev_failures"].to_numpy(dtype=float),
            track_unseen=True,
        )
        logits = X @ self.coef_ + self.intercept_
        logits = np.clip(logits, -30.0, 30.0)
        probs = 1.0 / (1.0 + np.exp(-logits))
        return np.clip(probs, 1e-6, 1.0 - 1e-6)

    def predict_sequence_probs(self, skills: Sequence[str], observations: Sequence[int]) -> np.ndarray:
        """Predict step-by-step probabilities for a single chronological sequence."""
        s_vec, f_vec = compute_pfa_counts_from_sequence(skills, observations)
        tmp_df = pd.DataFrame(
            {
                "skill": [str(s) for s in skills],
                "prev_successes": s_vec,
                "prev_failures": f_vec,
            }
        )
        return self.predict_proba(tmp_df)

    def get_skill_parameters(self) -> dict[str, dict[str, float]]:
        """Return effective (beta, gamma, rho) per training skill plus global fallback."""
        if not self.is_fitted_ or self.coef_ is None:
            raise RuntimeError("PFAModel must be fitted first.")
        k = len(self.skills_)
        g_succ = float(self.coef_[0])
        g_fail = float(self.coef_[1])
        out: dict[str, dict[str, float]] = {
            "__global_fallback__": {
                "beta": self.intercept_,
                "gamma": g_succ,
                "rho": g_fail,
            }
        }
        for idx, sk in enumerate(self.skills_):
            out[sk] = {
                "beta": float(self.intercept_ + self.coef_[2 + idx]),
                "gamma": float(g_succ + self.coef_[2 + k + idx]),
                "rho": float(g_fail + self.coef_[2 + 2 * k + idx]),
            }
        return out

    def count_parameters(self) -> int:
        if not self.is_fitted_ or self.coef_ is None:
            return 0
        return int(self.coef_.size + 1)

    def save(self, path: str | Path) -> Path:
        if not self.is_fitted_ or self.coef_ is None:
            raise RuntimeError("Cannot save an unfitted PFAModel.")
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "c_reg": self.c_reg,
            "max_iter": self.max_iter,
            "random_state": self.random_state,
            "skills": self.skills_,
            "coef": self.coef_.tolist(),
            "intercept": self.intercept_,
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> "PFAModel":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        model = cls(
            c_reg=float(payload["c_reg"]),
            max_iter=int(payload["max_iter"]),
            random_state=int(payload["random_state"]),
        )
        model.skills_ = list(payload["skills"])
        model._skill_to_idx = {sk: idx for idx, sk in enumerate(model.skills_)}
        model.coef_ = np.asarray(payload["coef"], dtype=float)
        model.intercept_ = float(payload["intercept"])
        model.is_fitted_ = True
        return model
