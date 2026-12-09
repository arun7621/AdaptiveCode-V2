from __future__ import annotations

import json
from pathlib import Path

from database.db import init_db
from services.analytics import get_dashboard_summary
from services.assessment import seed_demo_scripted_profile
from services.authentication import (
    create_or_get_session_demo_student,
    get_demo_password,
    reset_demo_student_data,
)
from services.research_loader import get_processed_dataset


DEPLOY_ROOT = Path(__file__).resolve().parent.parent


def test_public_demo_sessions_are_isolated_per_visitor(tmp_path):
    """Concurrent public visitors must receive isolated demo accounts so resetting A does not affect B."""
    db_file = tmp_path / "cloud_isolation.db"
    init_db(db_path=db_file)

    visitor_a = create_or_get_session_demo_student("visitor_aaaa11", db_path=db_file)
    visitor_b = create_or_get_session_demo_student("visitor_bbbb22", db_path=db_file)

    assert visitor_a["id"] != visitor_b["id"]
    assert visitor_a["username"] != visitor_b["username"]
    assert visitor_a["is_demo"] == 1
    assert visitor_b["is_demo"] == 1

    # Re-calling with same visitor token returns the same account
    assert create_or_get_session_demo_student("visitor_aaaa11", db_path=db_file)["id"] == visitor_a["id"]

    # Seed both profiles, then reset Visitor A -> Visitor B remains completely untouched
    seed_demo_scripted_profile(visitor_a["id"], db_path=db_file)
    seed_demo_scripted_profile(visitor_b["id"], db_path=db_file)
    assert get_dashboard_summary(visitor_a["id"], db_path=db_file)["total_attempts"] > 0
    assert get_dashboard_summary(visitor_b["id"], db_path=db_file)["total_attempts"] > 0

    reset_demo_student_data(visitor_a["id"], db_path=db_file)
    assert get_dashboard_summary(visitor_a["id"], db_path=db_file)["total_attempts"] == 0
    assert get_dashboard_summary(visitor_b["id"], db_path=db_file)["total_attempts"] == 21


def test_deployment_hygiene_no_secrets_oversized_or_raw_datasets():
    """Verify deployment constraints: zero hardcoded demo password, zero torch imports, <100MB files, valid JSON."""
    assert get_demo_password() != "Demo@1234"

    # Zero CodeWorkout student-level CSVs bundled in public package
    assert get_processed_dataset("Spring 2019 — First Attempts") is None
    assert get_processed_dataset("Fall 2019 — First Attempts") is None
    assert not (DEPLOY_ROOT / "data" / "raw").exists()
    assert not (DEPLOY_ROOT / "results" / "v2" / "final_benchmark" / "test_predictions.csv").exists()

    # Check normalized JSONs parse cleanly and stay well under GitHub 100 MB limit
    for rel in [
        "results/v2/dataset_summary.json",
        "results/v2/final_benchmark/frozen_protocol.json",
        "results/v2/final_benchmark/dataset_summary.json",
    ]:
        data = json.loads((DEPLOY_ROOT / rel).read_text(encoding="utf-8"))
        assert isinstance(data, dict)

    max_bytes = max(p.stat().st_size for p in DEPLOY_ROOT.rglob("*") if p.is_file())
    assert max_bytes < 10 * 1024 * 1024  # Strictly < 10 MB per file (far below 100 MB GitHub cap)

    # Confirm zero PyTorch references in runtime application code
    for folder in ["app.py", "views", "services", "models", "database"]:
        target = DEPLOY_ROOT / folder
        files = [target] if target.is_file() else list(target.rglob("*.py"))
        for f in files:
            src = f.read_text(encoding="utf-8")
            assert "import torch" not in src and "from torch" not in src
