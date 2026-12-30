"""Run from the repository root with python -m streamlit run app.py."""

from datetime import date
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from matplotlib.figure import Figure

from dchecker.data import LABELS
from dchecker.report import distribution, export_csv, predict, select_group

DEMO = Path(__file__).parent / "data/demo/reviews.csv"
MODEL = Path("artifacts/model.joblib")


def chart(summary: pd.DataFrame) -> Figure:
    figure = Figure(figsize=(8, 1.8), layout="constrained")
    ax = figure.subplots()
    ax.set_xlim(0, 1.25)
    ax.barh(LABELS, [1] * 3, color="#edf1f3", height=0.45)
    bars = ax.barh(LABELS, summary.share, color=["#b34c32", "#607991", "#00786d"], height=0.45)
    for bar, count in zip(bars, summary["count"], strict=True):
        ax.text(
            1.23,
            bar.get_y() + bar.get_height() / 2,
            f"{count:,}   {bar.get_width():.1%}",
            ha="right",
            va="center",
        )
    ax.invert_yaxis()
    ax.spines[:].set_visible(False)
    ax.xaxis.set_visible(False)
    ax.tick_params(axis="y", length=0, pad=10)
    return figure


def group_filters(rows: pd.DataFrame) -> pd.DataFrame:
    product = start = end = None
    with st.sidebar:
        if rows["product"].ne("").any():
            product = st.selectbox(
                "Product",
                [None, *sorted(rows["product"].unique())],
                format_func=lambda p: "All products" if p is None else p or "Missing product",
            )
        dates = rows.date[rows.date != ""]
        if len(dates):
            options = {
                "value": None,
                "min_value": date.fromisoformat(dates.min()),
                "max_value": date.fromisoformat(dates.max()),
                "format": "YYYY-MM-DD",
            }
            start = st.date_input("From", **options)
            end = st.date_input("Through", **options)
            if len(dates) < len(rows):
                st.caption("Date filters exclude undated reviews.")
    return select_group(rows, product=product, start=start, end=end)


def show_reviews(group: pd.DataFrame) -> None:
    st.subheader("Review details")
    sentiment = st.radio(
        "Predicted sentiment",
        [None, *LABELS],
        format_func=lambda s: s.title() if s else "All",
        horizontal=True,
    )
    visible = group if sentiment is None else group[group.prediction == sentiment]
    st.caption(f"Showing {len(visible)} of {len(group)} reviews. The chart keeps the full group.")
    if visible.empty:
        st.info("No predictions match this sentiment.")
        return
    columns = ["review_id", "text", "product", "date", "prediction"]
    visible = visible[columns]
    st.dataframe(
        visible,
        hide_index=True,
        width="stretch",
        column_config={
            "review_id": "ID",
            "text": st.column_config.TextColumn("Review", width="large"),
            "product": "Product",
            "date": "Date",
            "prediction": "Prediction",
        },
    )
    with st.expander("Read the full text"):
        selected = st.selectbox("Review ID", visible.review_id)
        st.text(visible.loc[visible.review_id == selected, "text"].iloc[0])
    st.download_button(
        "Download selected CSV",
        data=export_csv(visible),
        file_name="predictions.csv",
        mime="text/csv",
        on_click="ignore",
    )


def main() -> None:
    st.set_page_config(page_title="DChecker · Review sentiment")
    st.title("Review sentiment")
    st.caption("DChecker · Predictions describe only the selected reviews. Check individual texts.")
    if not MODEL.is_file():
        st.info("Train the local model from the repository root, then reload this page.")
        st.code("python -m dchecker train data/demo/train.csv --test-size 13")
        return

    with st.sidebar:
        st.header("Review sample")
        upload = st.file_uploader("Upload a UTF-8 CSV", type="csv")
        st.caption("Include a text column. Product and date (YYYY-MM-DD) are optional.")
        st.caption("The demo model uses synthetic training data and can miss negative feedback.")
    if upload is None:
        st.caption("Displaying 12 synthetic headphone reviews. Upload a CSV to replace them.")

    try:
        source = DEMO if upload is None else upload.getvalue()
        rows, audit = predict(source, joblib.load(MODEL))
        st.sidebar.caption(
            f"{audit['retained']} of {audit['input_rows']} rows kept · "
            f"{audit['empty_text']} empty · {audit['duplicates']} duplicates"
        )
        group = group_filters(rows)
    except (ValueError, OSError, EOFError) as exc:
        st.error(str(exc))
        return

    if group.empty:
        st.info("No reviews match the product and date filters.")
        return
    unit = "review" if len(group) == 1 else "reviews"
    st.subheader(f"Predicted shares · {len(group)} {unit}")
    if len(group) < 30:
        st.caption(
            "Small sample (under 30). A few errors can shift these percentages substantially."
        )
    st.pyplot(chart(distribution(group)), width="stretch")
    show_reviews(group)


if __name__ == "__main__":
    main()
