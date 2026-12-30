import json

import pytest

from dchecker.data import LABELS, read_reviews


def test_read_uploaded_csv_preserves_text_and_discards_extra_metadata():
    source = (
        " Text ,review_id,date,product,rating,email,label\r\n"
        '"  Great,\r\nreally great!  ",001,2024-02-29, A ,1,private,negative\r\n'
        "NA,002,,,,,unresolved\r\n"
    ).encode("utf-8-sig")
    frame, counts = read_reviews(source)

    assert frame.to_dict("list") == {
        "review_id": ["001", "002"],
        "text": ["  Great,\r\nreally great!  ", "NA"],
        "date": ["2024-02-29", ""],
        "product": ["A", ""],
    }
    assert counts == {
        "input_rows": 2,
        "retained": 2,
        "empty_text": 0,
        "duplicates": 0,
        "unresolved": 0,
    }


def test_file_input_deduplicates_before_counting_classes(tmp_path):
    source = tmp_path / "reviews.csv"
    source.write_text(
        "text,label,product,mixed,group_id,pilot\n"
        "Great  Fit, POSITIVE ,A,false,,\n"
        "Ｇreat fit,positive,B,1,g,True\n"
        "USB cable included,neutral,A,0,,0\n"
        "Hard to tell,unresolved,A,0,,0\n"
        "   ,,,,,\n"
        "\n",
        encoding="utf-8",
    )
    frame, counts = read_reviews(source, labeled=True)

    assert frame.text.tolist() == ["Great  Fit", "USB cable included"]
    assert frame["product"].tolist() == ["A", "A"]
    assert frame.date.tolist() == ["", ""]
    assert frame.label.tolist() == ["positive", "neutral"]
    assert frame.review_id.is_unique
    assert frame.group_id.tolist() == ["g", frame.review_id.iloc[1]]
    assert frame.pilot.tolist() == frame.mixed.tolist() == [True, False]
    assert json.loads(json.dumps(counts)) == {
        "input_rows": 6,
        "empty_text": 2,
        "duplicates": 1,
        "unresolved": 1,
        "retained": 2,
        "positive": 1,
        "neutral": 1,
        "negative": 0,
    }


def test_inference_requires_only_text():
    frame, counts = read_reviews(b"text\nnot good\nGood\ngood\n")
    assert frame.text.tolist() == ["not good", "Good"]
    assert frame.review_id.is_unique
    assert frame["product"].tolist() == frame.date.tolist() == ["", ""]
    assert counts["duplicates"] == 1


def test_default_training_metadata():
    frame, counts = read_reviews(b"text,label\nBad,negative\n", labeled=True)
    assert frame.group_id.equals(frame.review_id)
    assert not frame.pilot.any() and not frame.mixed.any()
    assert [counts[key] for key in LABELS] == [1, 0, 0]


@pytest.mark.parametrize(
    ("source", "message"),
    [
        (b"", "header"),
        (b"text,\na,b", "header"),
        (b"text,TEXT\na,b", "unique"),
        (b"text;product\na;b", "text"),
        (b"text\n\xff", "UTF-8"),
        (b"text\na\x00b", "NUL"),
        (b"text,product\na", "Line 2"),
        (b"text\na,b", "Line 2"),
        (b'text\n"unclosed', "Invalid CSV"),
        (b"text\n   \n", "No usable"),
        (b"text,review_id\nhello, ", "review_id"),
        (b"text,review_id\na,1\nb,1", "review_id"),
    ],
)
def test_invalid_files_fail_clearly(source, message):
    with pytest.raises(ValueError, match=message):
        read_reviews(source)


@pytest.mark.parametrize("value", ["2025-02-29", "2024-1-01", "20261231", "2026-W01-1", "NaT"])
def test_only_valid_calendar_dates(value):
    with pytest.raises(ValueError, match="Line 2.*YYYY-MM-DD"):
        read_reviews(f"text,date\na,{value}\n".encode())


@pytest.mark.parametrize(
    ("source", "message"),
    [
        (b"text\na", "label"),
        (b"text,label\na,", "label"),
        (b"text,label\na,uncertain", "label"),
        (b"text,label\na,unresolved", "No usable"),
        (b"text,label,pilot\na,negative,2", "pilot"),
        (b"text,label,mixed\na,positive,maybe", "mixed"),
        (b"text,label\na,negative\n A,positive", "conflicting labels"),
        (b"text,label,group_id\na,negative,g1\na,negative,g2", "conflicting group_id"),
    ],
)
def test_invalid_annotations(source, message):
    with pytest.raises(ValueError, match=message):
        read_reviews(source, labeled=True)
