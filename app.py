"""E-Commerce Profitability & Management Decision-Support Web Application."""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from analytics import (
    MARGIN_DENOM_NET,
    MARGIN_DENOM_REALIZED,
    REQUIRED_COLUMNS,
    DataValidationError,
    ScenarioParams,
    compute_kpis,
    compute_segment_summary,
    generate_management_insights,
    load_and_clean_csv,
    simulate_scenario,
    solve_goal_seek,
)

st.set_page_config(
    page_title="E-Commerce Profitability Decision Support",
    page_icon="📊",
    layout="wide",
)


def _format_inr(value: float) -> str:
    """Format a number in INR with clean thousands separators."""
    sign = "-" if value < 0 else ""
    return f"{sign}₹{abs(value):,.0f}"


def _clear_upload_state() -> None:
    """Remove session-specific dataset and derived state."""
    for key in ("upload_signature", "dataset_df", "dq_report"):
        st.session_state.pop(key, None)


def _handle_file_upload() -> None:
    """Render file uploader and manage session-only in-memory dataset state."""
    st.sidebar.header("1. Data Upload")
    st.sidebar.warning(
        "Privacy notice: Do not upload confidential, proprietary, or personal "
        "data to this public classroom application."
    )
    uploaded_file = st.sidebar.file_uploader(
        "Upload e-commerce orders CSV",
        type=["csv"],
        help="Processed strictly in memory for your current session only.",
    )

    if uploaded_file is None:
        if "dataset_df" in st.session_state:
            _clear_upload_state()
        return

    file_bytes = uploaded_file.getvalue()
    sig = (
        uploaded_file.name,
        len(file_bytes),
        hashlib.sha256(file_bytes).hexdigest(),
    )
    if st.session_state.get("upload_signature") != sig:
        _clear_upload_state()
        try:
            df, report = load_and_clean_csv(file_bytes)
            st.session_state["upload_signature"] = sig
            st.session_state["dataset_df"] = df
            st.session_state["dq_report"] = report
        except DataValidationError as err:
            st.error(f"Invalid dataset: {err}")


def _render_landing_instructions() -> None:
    """Show clear upload instructions when no valid dataset is loaded."""
    st.title("E-Commerce Profitability & Decision-Support Dashboard")
    st.info(
        "Upload a compatible e-commerce orders CSV file using the sidebar to begin. "
        "Your file is processed strictly in server memory for your current session only "
        "and is never saved to disk or shared across sessions."
    )
    st.subheader("Expected CSV Schema")
    st.markdown(
        "The uploaded CSV must include the following required columns (any filename is accepted):"
    )
    cols_per_row = 4
    cols_list = list(REQUIRED_COLUMNS)
    rows = [
        (cols_list[i : i + cols_per_row] + [""] * cols_per_row)[:cols_per_row]
        for i in range(0, len(cols_list), cols_per_row)
    ]
    st.table(pd.DataFrame(rows, columns=[f"Col {j+1}" for j in range(cols_per_row)]))


def _apply_sidebar_filters(df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Render segment filters in the sidebar and return filtered DataFrame + margin mode."""
    st.sidebar.header("2. Financial & Segment Filters")
    margin_denom = st.sidebar.radio(
        "Profit Margin Denominator",
        options=[MARGIN_DENOM_NET, MARGIN_DENOM_REALIZED],
        index=0,
        help=(
            "Net Sales includes all billed orders after discounts. "
            "Realized Net Sales excludes refunded sales on returned orders."
        ),
    )

    min_date = df["Order_Date"].min().date()
    max_date = df["Order_Date"].max().date()
    date_range = st.sidebar.date_input(
        "Order Date Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )
    if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
        start_d, end_d = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
    else:
        start_d = end_d = pd.Timestamp(date_range[0] if isinstance(date_range, (tuple, list)) else date_range)

    categories = sorted(df["Category"].dropna().unique().tolist())
    sel_cats = st.sidebar.multiselect("Category", categories, default=categories)

    campaigns = sorted(df["Campaign"].dropna().unique().tolist())
    sel_camps = st.sidebar.multiselect("Campaign", campaigns, default=campaigns)

    channels = sorted(df["Sales_Channel"].dropna().unique().tolist())
    sel_chans = st.sidebar.multiselect("Sales Channel", channels, default=channels)

    cities = sorted(df["City"].dropna().unique().tolist())
    sel_cities = st.sidebar.multiselect("City", cities, default=cities)

    ret_filter = st.sidebar.selectbox("Return Status", ["All", "Non-Returned Only", "Returned Only"])

    mask = (
        (df["Order_Date"] >= start_d)
        & (df["Order_Date"] <= end_d)
        & (df["Category"].isin(sel_cats))
        & (df["Campaign"].isin(sel_camps))
        & (df["Sales_Channel"].isin(sel_chans))
        & (df["City"].isin(sel_cities))
    )
    if ret_filter == "Non-Returned Only":
        mask &= ~df["Is_Returned"]
    elif ret_filter == "Returned Only":
        mask &= df["Is_Returned"]

    return df.loc[mask].copy(), margin_denom


def _render_overview_tab(df: pd.DataFrame, margin_denom: str) -> None:
    """Tab 1: Executive KPIs, Financial Reconciliation Waterfall, and Weekly Trend."""
    kpis = compute_kpis(df, margin_denom)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Gross Sales", _format_inr(kpis["gross_sales"]), f"{kpis['orders']:,} orders")
    c2.metric("Net Sales (Billed)", _format_inr(kpis["net_sales"]), f"Avg disc {kpis['avg_discount_pct']:.1f}%")
    c3.metric("Contribution Profit", _format_inr(kpis["contribution_profit"]), f"{kpis['profit_margin_pct']:.2f}% margin")
    c4.metric("Return Rate", f"{kpis['return_rate_pct']:.1f}%", f"{kpis['returned_orders']:,} returned")

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Realized Net Sales", _format_inr(kpis["realized_net_sales"]))
    c6.metric("Late Delivery Rate", f"{kpis['late_delivery_rate_pct']:.1f}%", f"Avg delay {kpis['avg_delivery_delay_hours']:+.1f}h")
    rating_str = f"{kpis['avg_rating']:.2f} / 5.0" if not np.isnan(kpis["avg_rating"]) else "N/A"
    c7.metric("Avg Customer Rating", rating_str)
    c8.metric("Loss-Making Orders", f"{kpis['loss_making_orders_pct']:.1f}%")

    st.subheader("Financial Reconciliation (Gross Sales to Contribution Profit)")
    col_wf, col_tbl = st.columns([3, 2])

    with col_wf:
        wf_fig = go.Figure(
            go.Waterfall(
                orientation="v",
                measure=[
                    "absolute",
                    "relative",
                    "total",
                    "relative",
                    "total",
                    "relative",
                    "relative",
                    "relative",
                    "total",
                ],
                x=[
                    "Gross Sales",
                    "Discounts",
                    "Net Sales",
                    "Refunded Returns",
                    "Realized Net Sales",
                    "Product Cost (COGS)",
                    "Delivery Cost",
                    "Return Handling",
                    "Contribution Profit",
                ],
                y=[
                    kpis["gross_sales"],
                    -kpis["discount_amount"],
                    0,
                    -kpis["refunded_sales"],
                    0,
                    -kpis["cogs"],
                    -kpis["delivery_cost"],
                    -kpis["return_handling_cost"],
                    0,
                ],
                connector={"line": {"color": "rgb(120, 120, 120)"}},
                decreasing={"marker": {"color": "#d62728"}},
                increasing={"marker": {"color": "#2ca02c"}},
                totals={"marker": {"color": "#1f77b4"}},
            )
        )
        wf_fig.update_layout(height=420, margin=dict(l=20, r=20, t=30, b=20), yaxis_title="INR (₹)")
        st.plotly_chart(wf_fig, width="stretch")

    with col_tbl:
        recon_rows = [
            ("Gross Sales (Units × List Price)", kpis["gross_sales"]),
            ("Less: Discounts", -kpis["discount_amount"]),
            ("Net Sales (Billed Revenue)", kpis["net_sales"]),
            ("Less: Refunded Sales on Returned Orders", -kpis["refunded_sales"]),
            ("Realized Net Sales", kpis["realized_net_sales"]),
            ("Less: Product Cost (Units × Unit Cost)", -kpis["cogs"]),
            ("Less: Delivery Cost", -kpis["delivery_cost"]),
            ("Less: Return Handling Cost", -kpis["return_handling_cost"]),
            ("Contribution Profit", kpis["contribution_profit"]),
        ]
        recon_df = pd.DataFrame(recon_rows, columns=["Line Item", "Amount (INR)"])
        recon_df["Amount (INR)"] = recon_df["Amount (INR)"].map(_format_inr)
        st.dataframe(recon_df, hide_index=True, width="stretch")

    with st.expander("Financial Definitions & Accounting Assumptions"):
        st.markdown(
            f"""
            - **Gross Sales** = `Units × List_Price_INR`
            - **Net Sales (Billed)** = `Net_Sales_INR` (after order discount; no double-counting of discounts)
            - **Realized Net Sales** = `Net_Sales_INR` for non-returned orders (`Returned == "No"`), and `₹0` for returned orders (`Returned == "Yes"`), reflecting full revenue refund on returns.
            - **Contribution Profit** = `Realized Net Sales - (Units × Unit_Cost_INR) - Delivery_Cost_INR - Return_Handling_Cost_INR`. Consistent with the dataset's accounting, product cost and outward delivery cost are incurred on all orders including returns.
            - **Profit Margin (%)** = `Contribution Profit / {margin_denom} × 100`.
            """
        )

    st.subheader("Weekly Revenue & Contribution Profit Trend")
    weekly = (
        df.groupby("Order_Week", as_index=False)
        .agg(
            Net_Sales_INR=("Net_Sales_INR", "sum"),
            Realized_Net_Sales_INR=("Realized_Net_Sales_INR", "sum"),
            Contribution_Profit_INR=("Contribution_Profit_INR", "sum"),
        )
        .sort_values("Order_Week")
    )
    trend_fig = px.line(
        weekly,
        x="Order_Week",
        y=["Net_Sales_INR", "Realized_Net_Sales_INR", "Contribution_Profit_INR"],
        markers=True,
        labels={"value": "INR (₹)", "Order_Week": "Week Starting", "variable": "Metric"},
    )
    trend_fig.update_layout(height=340, margin=dict(l=20, r=20, t=20, b=20))
    st.plotly_chart(trend_fig, width="stretch")


def _render_diagnostics_tab(df: pd.DataFrame, margin_denom: str) -> None:
    """Tab 2: Segment profitability, return drivers, discount impact, and delivery timeliness."""
    dim_options = {
        "Campaign": "Campaign",
        "Category": "Category",
        "Sales Channel": "Sales_Channel",
        "City": "City",
        "Product": "Product",
    }
    selected_label = st.selectbox("Select Business Dimension", list(dim_options.keys()))
    group_col = dim_options[selected_label]
    seg_df = compute_segment_summary(df, group_col, margin_denom)

    c1, c2 = st.columns(2)
    with c1:
        fig_prof = px.bar(
            seg_df.sort_values("Contribution_Profit_INR"),
            x="Contribution_Profit_INR",
            y=group_col,
            orientation="h",
            color="Profit_Margin_Pct",
            color_continuous_scale="RdYlGn",
            title=f"Contribution Profit & Margin (%) by {selected_label}",
            labels={"Contribution_Profit_INR": "Contribution Profit (₹)", "Profit_Margin_Pct": "Margin %"},
        )
        fig_prof.update_layout(height=380, margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig_prof, width="stretch")

    with c2:
        fig_ret = px.scatter(
            seg_df,
            x="Avg_Discount_Pct",
            y="Return_Rate_Pct",
            size="Net_Sales_INR",
            color="Profit_Margin_Pct",
            text=group_col,
            color_continuous_scale="RdYlGn",
            title=f"Discount vs Return Rate (bubble = Net Sales) by {selected_label}",
            labels={"Avg_Discount_Pct": "Avg Discount (%)", "Return_Rate_Pct": "Return Rate (%)"},
        )
        fig_ret.update_traces(textposition="top center")
        fig_ret.update_layout(height=380, margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig_ret, width="stretch")

    display_seg = seg_df[
        [
            group_col,
            "Orders",
            "Net_Sales_INR",
            "Contribution_Profit_INR",
            "Profit_Margin_Pct",
            "Return_Rate_Pct",
            "Late_Rate_Pct",
            "Avg_Discount_Pct",
            "Avg_Rating",
        ]
    ].copy()
    st.dataframe(
        display_seg.style.format(
            {
                "Orders": "{:,}",
                "Net_Sales_INR": "₹{:,.0f}",
                "Contribution_Profit_INR": "₹{:,.0f}",
                "Profit_Margin_Pct": "{:.2f}%",
                "Return_Rate_Pct": "{:.1f}%",
                "Late_Rate_Pct": "{:.1f}%",
                "Avg_Discount_Pct": "{:.1f}%",
                "Avg_Rating": "{:.2f}",
            }
        ),
        hide_index=True,
        width="stretch",
    )

    st.divider()
    c3, c4 = st.columns(2)

    with c3:
        st.subheader("Return Reasons Breakdown")
        ret_df = df[df["Is_Returned"]].copy()
        if ret_df.empty:
            st.info("No returned orders in the current filter selection.")
        else:
            ret_df["Return_Reason"] = ret_df["Return_Reason"].fillna("Unspecified")
            rr = (
                ret_df.groupby("Return_Reason", as_index=False)
                .agg(
                    Returned_Orders=("Order_ID", "count"),
                    Lost_Profit_INR=("Contribution_Profit_INR", "sum"),
                )
                .sort_values("Returned_Orders", ascending=False)
            )
            fig_rr = px.bar(
                rr,
                x="Returned_Orders",
                y="Return_Reason",
                orientation="h",
                title="Returned Orders by Reason",
                labels={"Returned_Orders": "Returned Orders", "Return_Reason": "Reason"},
            )
            fig_rr.update_layout(height=320, margin=dict(l=20, r=20, t=40, b=20))
            st.plotly_chart(fig_rr, width="stretch")

    with c4:
        st.subheader("Discount Band Impact on Margin")
        disc_band = pd.cut(
            df["Discount_Pct"],
            bins=[-0.01, 10, 25, 40, 100],
            labels=["0–10%", "10–25%", "25–40%", "40%+"],
        )
        band_df = compute_segment_summary(df.assign(Discount_Band=disc_band), "Discount_Band", margin_denom)
        fig_band = px.bar(
            band_df,
            x="Discount_Band",
            y="Profit_Margin_Pct",
            color="Profit_Margin_Pct",
            color_continuous_scale="RdYlGn",
            title="Profit Margin (%) by Discount Band",
            labels={"Discount_Band": "Discount Band", "Profit_Margin_Pct": "Profit Margin (%)"},
        )
        fig_band.update_layout(height=320, margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig_band, width="stretch")

    st.subheader("Delivery Timeliness vs Returns & Ratings")
    deliv_df = df.assign(Delivery_Status=np.where(df["Is_Late"], "Late", "On Time"))
    deliv_summary = compute_segment_summary(deliv_df, "Delivery_Status", margin_denom)[
        [
            "Delivery_Status",
            "Orders",
            "Return_Rate_Pct",
            "Avg_Rating",
            "Profit_Margin_Pct",
            "Avg_Profit_Per_Order_INR",
        ]
    ]
    st.dataframe(
        deliv_summary.style.format(
            {
                "Orders": "{:,}",
                "Return_Rate_Pct": "{:.1f}%",
                "Avg_Rating": "{:.2f}",
                "Profit_Margin_Pct": "{:.2f}%",
                "Avg_Profit_Per_Order_INR": "₹{:,.2f}",
            }
        ),
        hide_index=True,
        width="stretch",
    )


def _render_insights_tab(df: pd.DataFrame, margin_denom: str) -> None:
    """Tab 3: Dynamic Management Insights, Intervention Priorities, and Data Quality."""
    st.subheader("Management Insights")
    insights = generate_management_insights(df, margin_denom)
    for item in insights:
        if item["severity"] == "warning":
            st.warning(f"**{item['title']}**\n\n{item['detail']}")
        else:
            st.info(f"**{item['title']}**\n\n{item['detail']}")

    st.subheader("Priority Problem Areas (Lowest-Margin Campaign × Category Segments)")
    combo = (
        df.groupby(["Campaign", "Category"], as_index=False)
        .agg(
            Orders=("Order_ID", "count"),
            Net_Sales_INR=("Net_Sales_INR", "sum"),
            Realized_Net_Sales_INR=("Realized_Net_Sales_INR", "sum"),
            Contribution_Profit_INR=("Contribution_Profit_INR", "sum"),
            Return_Rate_Pct=("Is_Returned", lambda s: float(s.mean() * 100.0)),
            Avg_Discount_Pct=("Discount_Pct", "mean"),
            Late_Rate_Pct=("Is_Late", lambda s: float(s.mean() * 100.0)),
        )
    )
    denom_col = "Realized_Net_Sales_INR" if margin_denom == MARGIN_DENOM_REALIZED else "Net_Sales_INR"
    combo["Profit_Margin_Pct"] = np.where(
        combo[denom_col] > 0, combo["Contribution_Profit_INR"] / combo[denom_col] * 100.0, 0.0
    )
    combo = combo.sort_values("Contribution_Profit_INR", ascending=True).head(8)
    st.dataframe(
        combo[
            [
                "Campaign",
                "Category",
                "Orders",
                "Net_Sales_INR",
                "Contribution_Profit_INR",
                "Profit_Margin_Pct",
                "Return_Rate_Pct",
                "Avg_Discount_Pct",
                "Late_Rate_Pct",
            ]
        ].style.format(
            {
                "Orders": "{:,}",
                "Net_Sales_INR": "₹{:,.0f}",
                "Contribution_Profit_INR": "₹{:,.0f}",
                "Profit_Margin_Pct": "{:.2f}%",
                "Return_Rate_Pct": "{:.1f}%",
                "Avg_Discount_Pct": "{:.1f}%",
                "Late_Rate_Pct": "{:.1f}%",
            }
        ),
        hide_index=True,
        width="stretch",
    )

    report = st.session_state.get("dq_report")
    if report is not None:
        with st.expander("Data Quality & Cleaning Summary (Full Uploaded Dataset)"):
            st.markdown(
                f"""
                - **Rows loaded:** {report.raw_rows:,} raw rows → {report.clean_rows:,} valid rows
                - **Duplicate Order IDs removed:** {report.duplicate_order_ids:,}
                - **Invalid dates / numeric rows dropped:** {report.invalid_dates_dropped:,} / {report.invalid_numeric_rows_dropped:,}
                - **City name normalizations:** {report.city_normalizations if report.city_normalizations else 'None needed'}
                - **Missing Customer Ratings:** {report.missing_ratings_count:,} ({report.missing_ratings_pct:.1f}% of rows; excluded from average rating)
                - **Financial reconciliation check (max |reported - calculated profit|):** ₹{report.reconciliation_max_diff_inr:.6f}
                """
            )


def _render_simulator_tab(df: pd.DataFrame, margin_denom: str) -> None:
    """Tab 4: What-If Scenario Simulator and Goal-Seeking Solver."""
    st.subheader("What-If Sensitivity & Scenario Simulator")
    st.caption(
        "All scenario outputs are hypothetical estimates based on accounting relationships "
        "in the filtered data, not guaranteed outcomes or causal predictions."
    )

    scope_col, scope_val_col = st.columns(2)
    with scope_col:
        scope_type = st.selectbox(
            "Intervention Scope",
            ["All Filtered Orders", "Specific Campaign", "Specific Category", "Specific Sales Channel"],
        )
    scope_mask = None
    with scope_val_col:
        if scope_type == "Specific Campaign":
            val = st.selectbox("Select Campaign", sorted(df["Campaign"].unique().tolist()))
            scope_mask = df["Campaign"] == val
        elif scope_type == "Specific Category":
            val = st.selectbox("Select Category", sorted(df["Category"].unique().tolist()))
            scope_mask = df["Category"] == val
        elif scope_type == "Specific Sales Channel":
            val = st.selectbox("Select Sales Channel", sorted(df["Sales_Channel"].unique().tolist()))
            scope_mask = df["Sales_Channel"] == val
        else:
            st.markdown("*Applies to all orders in the current filter selection.*")

    s1, s2, s3 = st.columns(3)
    with s1:
        disc_delta = st.slider("Discount Adjustment (percentage points)", -20.0, 10.0, 0.0, 0.5)
        ret_red = st.slider("Return Rate Reduction (% relative)", -20.0, 60.0, 0.0, 2.5)
    with s2:
        cogs_red = st.slider("Unit Cost / COGS Reduction (%)", -10.0, 25.0, 0.0, 0.5)
        deliv_red = st.slider("Delivery Cost Reduction (%)", -10.0, 30.0, 0.0, 1.0)
    with s3:
        ret_hand_red = st.slider("Return Handling Cost Reduction (%)", 0.0, 40.0, 0.0, 2.5)
        elasticity = st.slider(
            "Demand Elasticity to Discount Cut (optional)",
            0.0,
            1.5,
            0.0,
            0.1,
            help="0.0 assumes constant order volume; >0 reduces volume when discounts are cut.",
        )

    params = ScenarioParams(
        discount_delta_pp=disc_delta,
        return_reduction_pct=ret_red,
        cogs_reduction_pct=cogs_red,
        delivery_cost_reduction_pct=deliv_red,
        return_handling_reduction_pct=ret_hand_red,
        demand_elasticity=elasticity,
    )
    sim = simulate_scenario(df, params, scope_mask=scope_mask, margin_denominator=margin_denom)
    base, scen, delta = sim["baseline"], sim["scenario"], sim["delta"]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Hypothetical Profit",
        _format_inr(scen["contribution_profit"]),
        f"{delta['contribution_profit']:+,.0f} INR vs actual",
    )
    m2.metric(
        "Hypothetical Margin",
        f"{scen['profit_margin_pct']:.2f}%",
        f"{delta['profit_margin_pct']:+.2f} pp",
    )
    m3.metric(
        "Hypothetical Return Rate",
        f"{scen['return_rate_pct']:.1f}%",
        f"{delta['return_rate_pct']:+.1f} pp",
        delta_color="inverse",
    )
    m4.metric(
        "Hypothetical Total Cost",
        _format_inr(scen["total_cost"]),
        f"{delta['total_cost']:+,.0f} INR",
        delta_color="inverse",
    )

    comp_df = pd.DataFrame(
        [
            ("Net Sales (Billed)", base["net_sales"], scen["net_sales"], delta["net_sales"]),
            ("Realized Net Sales", base["realized_net_sales"], scen["realized_net_sales"], delta["realized_net_sales"]),
            ("Total Costs", base["total_cost"], scen["total_cost"], delta["total_cost"]),
            ("Contribution Profit", base["contribution_profit"], scen["contribution_profit"], delta["contribution_profit"]),
        ],
        columns=["Metric", "Actual Historical (INR)", "Hypothetical Scenario (INR)", "Change (INR)"],
    )
    st.dataframe(
        comp_df.style.format(
            {
                "Actual Historical (INR)": "₹{:,.0f}",
                "Hypothetical Scenario (INR)": "₹{:,.0f}",
                "Change (INR)": "{:+,.0f}",
            }
        ),
        hide_index=True,
        width="stretch",
    )

    st.divider()
    st.subheader("Goal-Seeking: Find Feasible Levers for a Profitability Target")
    g1, g2 = st.columns(2)
    with g1:
        target_metric = st.selectbox(
            "Target Metric",
            ["Profit Margin (%)", "Contribution Profit (INR)"],
        )
    with g2:
        default_target = (
            round(base["profit_margin_pct"] + 5.0, 1)
            if target_metric == "Profit Margin (%)"
            else round(base["contribution_profit"] * 1.25, -3)
        )
        target_val = st.number_input("Target Value", value=float(default_target), step=1.0)

    b1, b2, b3, b4 = st.columns(4)
    max_disc_cut = b1.number_input("Max Discount Cut (pp)", min_value=0.0, max_value=30.0, value=10.0, step=1.0)
    max_ret_cut = b2.number_input("Max Return Reduction (%)", min_value=0.0, max_value=80.0, value=35.0, step=5.0)
    max_cogs_cut = b3.number_input("Max COGS Reduction (%)", min_value=0.0, max_value=30.0, value=10.0, step=1.0)
    max_deliv_cut = b4.number_input("Max Delivery Cost Cut (%)", min_value=0.0, max_value=40.0, value=15.0, step=1.0)

    if st.button("Run Goal Seek", type="primary"):
        gs = solve_goal_seek(
            df=df,
            target_metric=target_metric,
            target_value=target_val,
            max_discount_cut_pp=max_disc_cut,
            max_return_cut_pct=max_ret_cut,
            max_cogs_cut_pct=max_cogs_cut,
            max_delivery_cut_pct=max_deliv_cut,
            demand_elasticity=elasticity,
            scope_mask=scope_mask,
            margin_denominator=margin_denom,
        )
        status = gs["status"]
        if status == "already_achieved":
            st.success(gs["message"])
        elif status == "feasible":
            st.success(gs["message"])
            p = gs["params"]
            res_s = gs["result"]["scenario"]
            st.markdown(
                f"""
                **Suggested Balanced Intervention (on {scope_type}):**
                - Reduce average discount by **`{abs(p.discount_delta_pp):.2f} pp`**
                - Reduce return rate by **`{p.return_reduction_pct:.1f}%`** (relative)
                - Reduce unit cost (COGS) by **`{p.cogs_reduction_pct:.2f}%`**
                - Reduce delivery cost by **`{p.delivery_cost_reduction_pct:.2f}%`**

                **Projected Result:** Contribution Profit = **`{_format_inr(res_s['contribution_profit'])}`**,
                Profit Margin = **`{res_s['profit_margin_pct']:.2f}%`** (ceiling at full limits: `{gs['max_achievable_value']:,.2f}`).
                """
            )
        elif status == "proven_unattainable":
            st.error(gs["message"])
        else:
            st.warning(gs["message"])


def main() -> None:
    _handle_file_upload()
    df: pd.DataFrame | None = st.session_state.get("dataset_df")
    if df is None:
        _render_landing_instructions()
        return

    filtered_df, margin_denom = _apply_sidebar_filters(df)
    st.title("E-Commerce Profitability & Decision-Support Dashboard")

    if filtered_df.empty:
        st.warning("No orders match the current filter selection. Adjust your filters in the sidebar.")
        return

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Executive Overview",
            "Segment Diagnostics",
            "Management Insights",
            "What-If & Goal Seek",
        ]
    )
    with tab1:
        _render_overview_tab(filtered_df, margin_denom)
    with tab2:
        _render_diagnostics_tab(filtered_df, margin_denom)
    with tab3:
        _render_insights_tab(filtered_df, margin_denom)
    with tab4:
        _render_simulator_tab(filtered_df, margin_denom)


if __name__ == "__main__":
    main()
