import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from emotion_recognition.utils.metrics import compute_metrics


def test_compute_metrics_returns_expected_fields():
    report = compute_metrics(np.array([0, 1, 1]), np.array([0, 1, 0]))
    assert 0 <= report.accuracy <= 1
    assert 0 <= report.precision <= 1
    assert 0 <= report.recall <= 1
    assert 0 <= report.f1 <= 1
    assert report.confusion_matrix == [[1, 0], [1, 1]]

