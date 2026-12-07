"""Automated unit and Streamlit AppTest suite for analytics.py and app.py."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from analytics import (
    MARGIN_DENOM_NET,
    MARGIN_DENOM_REALIZED,
    DataValidationError,
    ScenarioParams,
    compute_kpis,
    compute_segment_summary,
    generate_management_insights,
    load_and_clean_csv,
    simulate_scenario,
    solve_goal_seek,
)

SAMPLE_SYNTHETIC_CSV = (
    "Order_ID,Order_Date,City,Category,Product,Sales_Channel,Campaign,Units,"
    "List_Price_INR,Discount_Pct,Gross_Sales_INR,Net_Sales_INR,Unit_Cost_INR,"
    "Delivery_Cost_INR,Return_Handling_Cost_INR,Promised_Delivery_Hours,"
    "Actual_Delivery_Hours,Returned,Return_Reason,Customer_Rating,Contribution_Profit_INR\n"
    "X1,2026-01-05,Jaipur,Books,Novel,Web,SpringPromo,2,500,10.0,1000,900.0,200,50,0,24,20,No,,4.5,450.0\n"
    "X2,2026-01-06,Bangalore,Books,Atlas,App,NoPromo,1,1000,20.0,1000,800.0,400,60,80,24,30,Yes,Damaged,2.0,-540.0\n"
)


def test_load_real_dataset_in_memory() -> None:
    raw = Path("orders.csv").read_bytes()
    df, report = load_and_clean_csv(raw)
    assert report.clean_rows == 30000
    assert "Bangalore" not in df["City"].values
    assert "Bengaluru" in df["City"].values
    assert report.reconciliation_max_diff_inr < 1e-9


def test_synthetic_modified_dataset_is_dynamic() -> None:
    df, report = load_and_clean_csv(SAMPLE_SYNTHETIC_CSV.encode("utf-8"))
    assert report.clean_rows == 2
    assert "Jaipur" in df["City"].values
    assert "Bengaluru" in df["City"].values
    kpis = compute_kpis(df, MARGIN_DENOM_NET)
    assert kpis["gross_sales"] == pytest.approx(2000.0)
    assert kpis["net_sales"] == pytest.approx(1700.0)
    assert kpis["realized_net_sales"] == pytest.approx(900.0)
    assert kpis["contribution_profit"] == pytest.approx(-90.0)
    insights = generate_management_insights(df, MARGIN_DENOM_NET)
    assert any("SpringPromo" in i["title"] or "NoPromo" in i["title"] for i in insights)


def test_invalid_csv_raises_meaningful_errors() -> None:
    with pytest.raises(DataValidationError, match="empty"):
        load_and_clean_csv(b"   ")

    missing_col_csv = b"Order_ID,Order_Date\n1,2026-01-01\n"
    with pytest.raises(DataValidationError, match="Missing required column"):
        load_and_clean_csv(missing_col_csv)

    bad_ret_csv = SAMPLE_SYNTHETIC_CSV.replace(",No,", ",Maybe,").encode("utf-8")
    with pytest.raises(DataValidationError, match="Returned"):
        load_and_clean_csv(bad_ret_csv)


def test_empty_filtered_dataframe_handling() -> None:
    df, _ = load_and_clean_csv(SAMPLE_SYNTHETIC_CSV.encode("utf-8"))
    empty_df = df.iloc[0:0]
    kpis = compute_kpis(empty_df)
    assert kpis["orders"] == 0
    assert kpis["contribution_profit"] == 0.0
    assert compute_segment_summary(empty_df, "Category").empty
    assert generate_management_insights(empty_df) == []


def test_what_if_zero_delta_reproduces_baseline() -> None:
    df, _ = load_and_clean_csv(SAMPLE_SYNTHETIC_CSV.encode("utf-8"))
    for denom in (MARGIN_DENOM_NET, MARGIN_DENOM_REALIZED):
        sim = simulate_scenario(df, ScenarioParams(), margin_denominator=denom)
        assert sim["scenario"]["contribution_profit"] == pytest.approx(
            sim["baseline"]["contribution_profit"], abs=1e-9
        )
        assert sim["scenario"]["profit_margin_pct"] == pytest.approx(
            sim["baseline"]["profit_margin_pct"], abs=1e-9
        )
        assert sim["scenario"]["return_rate_pct"] == pytest.approx(
            sim["baseline"]["return_rate_pct"], abs=1e-9
        )


def test_what_if_no_double_counting_return_handling() -> None:
    df, _ = load_and_clean_csv(SAMPLE_SYNTHETIC_CSV.encode("utf-8"))
    params = ScenarioParams(return_reduction_pct=50.0, return_handling_reduction_pct=20.0)
    sim = simulate_scenario(df, params)
    # Baseline return handling = 80; 0.5 * 0.8 = 0.4 -> 32.0
    assert sim["scenario"]["return_handling_cost"] == pytest.approx(32.0)


def test_goal_seek_statuses() -> None:
    df, _ = load_and_clean_csv(SAMPLE_SYNTHETIC_CSV.encode("utf-8"))

    res_already = solve_goal_seek(df, "Contribution Profit (INR)", -100.0, 10, 30, 10, 10)
    assert res_already["status"] == "already_achieved"

    res_feasible = solve_goal_seek(df, "Contribution Profit (INR)", 100.0, 10, 50, 10, 10)
    assert res_feasible["status"] == "feasible"
    assert res_feasible["result"]["scenario"]["contribution_profit"] >= 100.0 - 1e-4

    res_unattainable = solve_goal_seek(df, "Contribution Profit (INR)", 5000.0, 5, 10, 5, 5)
    assert res_unattainable["status"] == "proven_unattainable"

    res_not_found = solve_goal_seek(
        df, "Contribution Profit (INR)", 5000.0, 5, 10, 5, 5, demand_elasticity=0.5
    )
    assert res_not_found["status"] == "not_found"


def test_streamlit_app_renders_without_disk_dataset() -> None:
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path)).run(timeout=15)
    assert not at.exception
    assert any("Upload a compatible e-commerce orders CSV" in info.value for info in at.info)


def test_streamlit_app_clears_state_when_upload_removed() -> None:
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    df, report = load_and_clean_csv(SAMPLE_SYNTHETIC_CSV.encode("utf-8"))
    at = AppTest.from_file(str(app_path))
    at.session_state["upload_signature"] = ("custom_orders.csv", 123, "abc")
    at.session_state["dataset_df"] = df
    at.session_state["dq_report"] = report
    at.run(timeout=15)
    assert not at.exception
    # Because file_uploader has no file, _clear_upload_state() clears session data
    assert "dataset_df" not in at.session_state
    assert any("Upload a compatible e-commerce orders CSV" in info.value for info in at.info)
