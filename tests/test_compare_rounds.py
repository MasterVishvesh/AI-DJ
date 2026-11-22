"""Round comparison: shared pairs, edit distance, and the 30 percent line."""

from __future__ import annotations

from pathlib import Path

from scripts.compare_rounds import edit_distance, format_report


def test_edit_distance_counts_replacements() -> None:
    """One swapped song is one edit. The same order is zero."""
    assert edit_distance(["a", "b", "c"], ["a", "b", "c"]) == 0
    assert edit_distance(["a", "b", "c"], ["a", "c", "b"]) == 2


def test_the_report_names_the_pair_share(tmp_path: Path) -> None:
    """Two rounds that repeat every pair are over the 30 percent line."""
    path = tmp_path / "set_log.csv"
    header = "round,order,song,bars,entry_type,entry_move"
    rows = []
    for round_index in (1, 2):
        for order, song in enumerate("abcdefgh", start=1):
            rows.append(f"{round_index},{order},{song},32.0,intro,echo_cut_drop")
    path.write_text(header + "\n" + "\n".join(rows) + "\n", encoding="utf-8")
    report = format_report(path)
    assert "identical consecutive pairs 100%" in report
    assert "order edit distance 0" in report
    assert "no: more than 30 percent" in report
    assert "round 1 window bars  min 32.0  median 32.0  max 32.0" in report
    assert "intro 8" in report
