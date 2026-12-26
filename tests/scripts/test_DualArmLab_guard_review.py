"""已停机的数采复核被中断时，保留失败记录和复核入口。"""

import json
import shlex
from argparse import Namespace
from contextlib import nullcontext
from unittest.mock import Mock

import pytest

from scripts.DualArmLab import manual_collect as collect

pytestmark = pytest.mark.dataset


@pytest.mark.parametrize("error", [KeyboardInterrupt(), RuntimeError("解码失败")])
def test_interrupted_pick_review_keeps_stop_and_retry(tmp_path, monkeypatch, error):
    path = tmp_path / "test data"
    session = {
        "batch_id": "BPilot",
        "trial_id": "PIL01",
        "split": "pilot",
        "stages": {},
        "status": "待复核",
        "qc": {"hard_errors": [{"code": "write_failed"}]},
    }
    target = collect._session_path(path, "BPilot", "PIL01")
    target.with_suffix("").mkdir(parents=True)
    collect._save_session(target, session)
    review = Mock(side_effect=error)
    monkeypatch.setattr(collect, "_pick_review", review)
    with pytest.raises(KeyboardInterrupt) if isinstance(error, KeyboardInterrupt) else nullcontext():
        collect._after_record(Namespace(no_auto_pick=False, stages=None), path, session)
    review.assert_called_once()
    saved = json.loads(target.read_text())
    assert saved["status"] == "待复核" and saved["qc"] == session["qc"]
    assert not saved["stages"] and not saved.get("pick_review")
    issue = saved["pick_review_error"]
    assert type(error).__name__ in issue["reason"]
    assert shlex.split(issue["retry"])[2:] == [
        "record", "suggest", "--pick-only", "--output-root", str(path),
        "--batch-id", "BPilot", "--trial-id", "PIL01",
    ]
