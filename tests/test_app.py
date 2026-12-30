from datetime import date
from pathlib import Path

from streamlit.testing.v1 import AppTest

from dchecker.experiment import train

ROOT = Path(__file__).resolve().parents[1]


def test_fresh_install_shows_training_command(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=15).run()
    assert not app.exception
    assert "python -m dchecker train" in app.code[0].value
    assert not app.dataframe


def test_filters_change_table_and_summary_at_different_scopes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    train(ROOT / "data/demo/train.csv", tmp_path / "artifacts", test_size=13)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=15).run()
    assert not app.exception
    assert len(app.dataframe[0].value) == 12
    app.sidebar.selectbox[0].select("Arc Air").run()
    assert len(app.dataframe[0].value) == 6
    header = app.subheader[0].value
    app.radio[0].set_value("neutral").run()
    assert app.subheader[0].value == header
    assert len(app.dataframe[0].value) == 4
    app.date_input[1].set_value(date(2026, 9, 15)).run()
    assert app.dataframe[0].value.review_id.tolist() == ["R002"]
    assert "2 reviews" in app.subheader[0].value
    app.date_input[0].set_value(date(2026, 10, 15)).run()
    assert "start date" in app.error[0].value
    assert not app.dataframe
    assert not app.exception
