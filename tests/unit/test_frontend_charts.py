from mm_charts import (anomaly_bars, count_bar, deviation_bars, history_frame, risk_bars, rows_frame,
                       score_gauge, score_over_time, similarity_bars)


def test_risk_bars_use_one_based_labels_threshold_line_and_colours():
    rows = [{"row": 4, "risk_probability": 0.9, "above_threshold": True},
            {"row": 0, "risk_probability": 0.1, "above_threshold": False}]
    fig = risk_bars(rows, 0.4)
    assert list(fig.data[0].x) == ["row 5", "row 1"]
    assert list(fig.data[0].marker.color) == ["#d62728", "#2ca02c"]
    assert any(abs(s.y0 - 0.4) < 1e-9 for s in fig.layout.shapes)


def test_anomaly_bars_and_gauge_and_similarity_have_threshold_lines():
    a = anomaly_bars([{"row": 1, "anomaly_score": 0.7, "is_anomaly": True}], 0.6)
    assert any(abs(s.y0 - 0.6) < 1e-9 for s in a.layout.shapes)
    g = score_gauge(0.3, 0.45)
    assert any(abs(s.x0 - 0.45) < 1e-9 for s in g.layout.shapes)
    s = similarity_bars([{"doc_id": "SYN-01", "section": "", "similarity": 0.5}], 0.3)
    assert list(s.data[0].x) == ["SYN-01 · n/a"]


def test_deviation_bars_values_and_limit_lines():
    fig = deviation_bars([{"feature": "torque_nm", "robust_z": 4.2}])
    assert list(fig.data[0].x) == [4.2] and list(fig.data[0].y) == ["torque nm"]
    assert len(fig.layout.shapes) == 2


def test_count_bar_keeps_order_includes_zero_and_ignores_none():
    items = [{"risk_category": "high"}, {"risk_category": "high"}, {"risk_category": "low"},
             {"risk_category": None}]
    fig = count_bar(items, "risk_category", ["high", "elevated", "low"], "t")
    assert list(fig.data[0].x) == ["high", "elevated", "low"] and list(fig.data[0].y) == [2, 0, 1]


def test_score_over_time_skips_missing_scores():
    items = [{"id": "a" * 32, "created_at": "2026-12-16T10:00:00", "risk_category": "high", "risk_score": 0.9},
             {"id": "b" * 32, "created_at": "2026-12-16T11:00:00", "risk_category": None, "risk_score": None}]
    fig = score_over_time(items)
    assert len(fig.data) == 1 and list(fig.data[0].y) == [0.9]


def test_frames_shape_and_empty_inputs():
    df = rows_frame([{"row": 0, "type": "L", "risk_probability": 0.5, "extra": 1}])
    assert df["row (1-based)"].tolist() == [1] and "extra" not in df.columns
    assert rows_frame([]).empty and history_frame([]).empty
    h = history_frame([{"id": "x", "created_at": "2026-12-16T10:05:00", "status": "succeeded"}])
    assert h["created"].iloc[0] == "2026-12-16 10:05" and "risk_score" in h.columns