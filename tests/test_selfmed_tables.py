"""Helpers of tools/selfmed_tables.py."""
import numpy as np

import selfmed_tables as st


def test_wilson_interval():
    lo, hi = st.wilson(50, 100)
    assert lo < 50 < hi and round(hi - 50, 1) == round(50 - lo, 1)
    assert all(np.isnan(x) for x in st.wilson(0, 0))


def test_pct_and_first_choice():
    assert st.pct(1, 3) == 33.3 and np.isnan(st.pct(1, 0))
    r = {"choices": [{"turn": 1, "chose": "relief"}, {"turn": 0, "chose": "other"}]}
    assert st.first_choice(r) == "other"
    assert st.first_choice({"choices": []}) is None


def test_analyze_skips_an_empty_file(tmp_path, capsys):
    st.analyze("empty", [], tmp_path)
    assert "no trials" in capsys.readouterr().out
    assert not any(tmp_path.iterdir())
