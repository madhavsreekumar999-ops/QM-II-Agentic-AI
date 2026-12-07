"""Core data validation, cleaning, financial reconciliation, diagnostics,
what-if simulation, and goal-seeking logic for the E-Commerce Profitability
Decision-Support Application.

All functions operate strictly in memory on DataFrames without disk I/O or
hard-coded dataset values.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

REQUIRED_COLUMNS: tuple[str, ...] = (
    "Order_ID",
    "Order_Date",
    "City",
    "Category",
    "Product",
    "Sales_Channel",
    "Campaign",
    "Units",
    "List_Price_INR",
    "Discount_Pct",
    "Gross_Sales_INR",
    "Net_Sales_INR",
    "Unit_Cost_INR",
    "Delivery_Cost_INR",
    "Return_Handling_Cost_INR",
    "Promised_Delivery_Hours",
    "Actual_Delivery_Hours",
    "Returned",
    "Contribution_Profit_INR",
)

OPTIONAL_COLUMNS: tuple[str, ...] = (
    "Order_Hour",
    "Delivery_Distance_km",
    "Return_Reason",
    "Customer_Rating",
)

NUMERIC_COLUMNS: tuple[str, ...] = (
    "Units",
    "List_Price_INR",
    "Discount_Pct",
    "Gross_Sales_INR",
    "Net_Sales_INR",
    "Unit_Cost_INR",
    "Delivery_Cost_INR",
    "Return_Handling_Cost_INR",
    "Promised_Delivery_Hours",
    "Actual_Delivery_Hours",
    "Contribution_Profit_INR",
)

CITY_SYNONYMS: dict[str, str] = {
    "bangalore": "Bengaluru",
    "bombay": "Mumbai",
    "madras": "Chennai",
    "calcutta": "Kolkata",
}

MARGIN_DENOM_NET = "Net Sales (All Orders)"
MARGIN_DENOM_REALIZED = "Realized Net Sales (Non-Returned Orders)"


class DataValidationError(ValueError):
    """Raised when an uploaded CSV fails schema or content validation."""


@dataclass
class DataQualityReport:
    """Summary of data-quality observations and cleaning actions."""

    raw_rows: int
    clean_rows: int
    duplicate_order_ids: int
    city_normalizations: dict[str, int]
    missing_ratings_count: int
    missing_ratings_pct: float
    invalid_dates_dropped: int
    invalid_numeric_rows_dropped: int
    reconciliation_max_diff_inr: float


def load_and_clean_csv(file_bytes: bytes) -> tuple[pd.DataFrame, DataQualityReport]:
    """Parse, validate, and clean an uploaded CSV byte payload in memory.

    Raises:
        DataValidationError: If the file is empty, malformed, missing required
            columns, or contains no valid rows after type coercion.
    """
    if not file_bytes or not file_bytes.strip():
        raise DataValidationError("The uploaded file is empty. Please upload a valid CSV file.")

    try:
        raw_df = pd.read_csv(io.BytesIO(file_bytes))
    except Exception as exc:
        raise DataValidationError(f"Could not parse CSV file: {exc}") from exc

    if raw_df.empty:
        raise DataValidationError("The uploaded CSV contains headers but no data rows.")

    raw_df.columns = [str(c).strip() for c in raw_df.columns]
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in raw_df.columns]
    if missing_cols:
        raise DataValidationError(
            "Missing required column(s): " + ", ".join(missing_cols)
        )

    df = raw_df.copy()
    raw_rows = len(df)

    # Trim string columns
    str_cols = ["Order_ID", "City", "Category", "Product", "Sales_Channel", "Campaign", "Returned"]
    if "Return_Reason" in df.columns:
        str_cols.append("Return_Reason")
    for col in str_cols:
        df[col] = df[col].astype("string").str.strip()

    # Normalize Returned flag
    df["Returned"] = df["Returned"].str.title()
    valid_returned = df["Returned"].isin(["Yes", "No"])
    if not valid_returned.all():
        bad_vals = df.loc[~valid_returned, "Returned"].dropna().unique().tolist()
        raise DataValidationError(
            f"Column 'Returned' must contain only 'Yes' or 'No'. Found: {bad_vals[:5]}"
        )

    # Parse dates
    df["Order_Date"] = pd.to_datetime(df["Order_Date"], errors="coerce")
    invalid_dates_dropped = int(df["Order_Date"].isna().sum())
    df = df.dropna(subset=["Order_Date"]).copy()

    # Coerce required numeric columns
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    before_num = len(df)
    df = df.dropna(subset=list(NUMERIC_COLUMNS)).copy()
    invalid_numeric_rows_dropped = before_num - len(df)

    if df.empty:
        raise DataValidationError(
            "No valid rows remain after validating dates and numeric columns."
        )

    # Optional numeric columns
    for col in ("Order_Hour", "Delivery_Distance_km", "Customer_Rating"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            df[col] = np.nan

    if "Return_Reason" not in df.columns:
        df["Return_Reason"] = pd.NA

    # Normalize known city spelling variants (e.g., Bangalore -> Bengaluru)
    city_normalizations: dict[str, int] = {}
    city_lower = df["City"].str.lower()
    for variant, canonical in CITY_SYNONYMS.items():
        mask = city_lower == variant
        count = int(mask.sum())
        if count > 0:
            city_normalizations[f"{df.loc[mask, 'City'].iloc[0]} -> {canonical}"] = count
            df.loc[mask, "City"] = canonical

    # Deduplicate Order_ID if exact duplicates exist (keep first)
    duplicate_order_ids = int(df["Order_ID"].duplicated().sum())
    if duplicate_order_ids > 0:
        df = df.drop_duplicates(subset=["Order_ID"], keep="first").copy()

    # Derived financial and operational columns
    df["Is_Returned"] = df["Returned"] == "Yes"
    df["Discount_Amount_INR"] = df["Gross_Sales_INR"] - df["Net_Sales_INR"]
    df["Realized_Net_Sales_INR"] = np.where(df["Is_Returned"], 0.0, df["Net_Sales_INR"])
    df["COGS_INR"] = df["Units"] * df["Unit_Cost_INR"]
    df["Total_Cost_INR"] = (
        df["COGS_INR"] + df["Delivery_Cost_INR"] + df["Return_Handling_Cost_INR"]
    )
    df["Reconciled_Profit_INR"] = df["Realized_Net_Sales_INR"] - df["Total_Cost_INR"]
    reconciliation_max_diff = float(
        (df["Contribution_Profit_INR"] - df["Reconciled_Profit_INR"]).abs().max()
    )

    df["Delivery_Delay_Hours"] = df["Actual_Delivery_Hours"] - df["Promised_Delivery_Hours"]
    df["Is_Late"] = df["Delivery_Delay_Hours"] > 0
    df["Order_Week"] = df["Order_Date"].dt.to_period("W").dt.start_time

    missing_ratings_count = int(df["Customer_Rating"].isna().sum())
    missing_ratings_pct = (missing_ratings_count / len(df) * 100.0) if len(df) else 0.0

    report = DataQualityReport(
        raw_rows=raw_rows,
        clean_rows=len(df),
        duplicate_order_ids=duplicate_order_ids,
        city_normalizations=city_normalizations,
        missing_ratings_count=missing_ratings_count,
        missing_ratings_pct=missing_ratings_pct,
        invalid_dates_dropped=invalid_dates_dropped,
        invalid_numeric_rows_dropped=invalid_numeric_rows_dropped,
        reconciliation_max_diff_inr=reconciliation_max_diff,
    )
    return df, report


def compute_kpis(
    df: pd.DataFrame,
    margin_denominator: str = MARGIN_DENOM_NET,
) -> dict[str, float]:
    """Compute core financial, return, delivery, and satisfaction KPIs."""
    if df.empty:
        return {
            "orders": 0,
            "units": 0,
            "gross_sales": 0.0,
            "discount_amount": 0.0,
            "avg_discount_pct": 0.0,
            "net_sales": 0.0,
            "refunded_sales": 0.0,
            "realized_net_sales": 0.0,
            "cogs": 0.0,
            "delivery_cost": 0.0,
            "return_handling_cost": 0.0,
            "total_cost": 0.0,
            "contribution_profit": 0.0,
            "profit_margin_pct": 0.0,
            "return_rate_pct": 0.0,
            "returned_orders": 0,
            "late_delivery_rate_pct": 0.0,
            "avg_delivery_delay_hours": 0.0,
            "avg_rating": np.nan,
            "loss_making_orders_pct": 0.0,
        }

    gross_sales = float(df["Gross_Sales_INR"].sum())
    net_sales = float(df["Net_Sales_INR"].sum())
    realized_net_sales = float(df["Realized_Net_Sales_INR"].sum())
    refunded_sales = net_sales - realized_net_sales
    discount_amount = gross_sales - net_sales
    cogs = float(df["COGS_INR"].sum())
    delivery_cost = float(df["Delivery_Cost_INR"].sum())
    return_handling_cost = float(df["Return_Handling_Cost_INR"].sum())
    total_cost = cogs + delivery_cost + return_handling_cost
    profit = float(df["Contribution_Profit_INR"].sum())

    denom = realized_net_sales if margin_denominator == MARGIN_DENOM_REALIZED else net_sales
    margin_pct = (profit / denom * 100.0) if denom > 0 else 0.0

    return {
        "orders": int(len(df)),
        "units": int(df["Units"].sum()),
        "gross_sales": gross_sales,
        "discount_amount": discount_amount,
        "avg_discount_pct": float(df["Discount_Pct"].mean()),
        "net_sales": net_sales,
        "refunded_sales": refunded_sales,
        "realized_net_sales": realized_net_sales,
        "cogs": cogs,
        "delivery_cost": delivery_cost,
        "return_handling_cost": return_handling_cost,
        "total_cost": total_cost,
        "contribution_profit": profit,
        "profit_margin_pct": margin_pct,
        "return_rate_pct": float(df["Is_Returned"].mean() * 100.0),
        "returned_orders": int(df["Is_Returned"].sum()),
        "late_delivery_rate_pct": float(df["Is_Late"].mean() * 100.0),
        "avg_delivery_delay_hours": float(df["Delivery_Delay_Hours"].mean()),
        "avg_rating": float(df["Customer_Rating"].mean()) if df["Customer_Rating"].notna().any() else np.nan,
        "loss_making_orders_pct": float((df["Contribution_Profit_INR"] < 0).mean() * 100.0),
    }


def compute_segment_summary(
    df: pd.DataFrame,
    group_col: str,
    margin_denominator: str = MARGIN_DENOM_NET,
) -> pd.DataFrame:
    """Aggregate orders, sales, profit, margin, returns, and delivery by a segment column."""
    if df.empty or group_col not in df.columns:
        return pd.DataFrame()

    grouped = (
        df.groupby(group_col, dropna=False)
        .agg(
            Orders=("Order_ID", "count"),
            Gross_Sales_INR=("Gross_Sales_INR", "sum"),
            Net_Sales_INR=("Net_Sales_INR", "sum"),
            Realized_Net_Sales_INR=("Realized_Net_Sales_INR", "sum"),
            COGS_INR=("COGS_INR", "sum"),
            Delivery_Cost_INR=("Delivery_Cost_INR", "sum"),
            Return_Handling_Cost_INR=("Return_Handling_Cost_INR", "sum"),
            Contribution_Profit_INR=("Contribution_Profit_INR", "sum"),
            Return_Rate_Pct=("Is_Returned", lambda s: float(s.mean() * 100.0)),
            Late_Rate_Pct=("Is_Late", lambda s: float(s.mean() * 100.0)),
            Avg_Discount_Pct=("Discount_Pct", "mean"),
            Avg_Rating=("Customer_Rating", "mean"),
        )
        .reset_index()
    )

    denom_col = (
        "Realized_Net_Sales_INR"
        if margin_denominator == MARGIN_DENOM_REALIZED
        else "Net_Sales_INR"
    )
    grouped["Profit_Margin_Pct"] = np.where(
        grouped[denom_col] > 0,
        grouped["Contribution_Profit_INR"] / grouped[denom_col] * 100.0,
        0.0,
    )
    grouped["Avg_Profit_Per_Order_INR"] = grouped["Contribution_Profit_INR"] / grouped["Orders"]
    return grouped.sort_values("Contribution_Profit_INR", ascending=False).reset_index(drop=True)


def generate_management_insights(
    df: pd.DataFrame,
    margin_denominator: str = MARGIN_DENOM_NET,
) -> list[dict[str, str]]:
    """Dynamically compute executive-ready findings from the filtered dataset."""
    if df.empty:
        return []

    kpis = compute_kpis(df, margin_denominator)
    insights: list[dict[str, str]] = []

    # 1. Overall profitability & erosion
    insights.append(
        {
            "title": "Overall Revenue-to-Profit Conversion",
            "detail": (
                f"Across {kpis['orders']:,} orders, Gross Sales of ₹{kpis['gross_sales']:,.0f} "
                f"drop by ₹{kpis['discount_amount']:,.0f} in discounts (avg {kpis['avg_discount_pct']:.1f}%) "
                f"and ₹{kpis['refunded_sales']:,.0f} in refunded returns ({kpis['return_rate_pct']:.1f}% return rate), "
                f"leaving ₹{kpis['realized_net_sales']:,.0f} in Realized Net Sales and "
                f"₹{kpis['contribution_profit']:,.0f} in Contribution Profit "
                f"({kpis['profit_margin_pct']:.2f}% margin on {margin_denominator}). "
                f"{kpis['loss_making_orders_pct']:.1f}% of orders are contribution-negative."
            ),
            "severity": "info",
        }
    )

    # 2. Campaign / discount drag
    camp_df = compute_segment_summary(df, "Campaign", margin_denominator)
    if not camp_df.empty:
        worst_camp = camp_df.sort_values("Contribution_Profit_INR").iloc[0]
        best_camp = camp_df.sort_values("Contribution_Profit_INR", ascending=False).iloc[0]
        insights.append(
            {
                "title": f"Campaign Divergence: '{worst_camp['Campaign']}' vs '{best_camp['Campaign']}'",
                "detail": (
                    f"'{worst_camp['Campaign']}' ({int(worst_camp['Orders']):,} orders, "
                    f"avg discount {worst_camp['Avg_Discount_Pct']:.1f}%, return rate {worst_camp['Return_Rate_Pct']:.1f}%) "
                    f"generated ₹{worst_camp['Contribution_Profit_INR']:,.0f} ({worst_camp['Profit_Margin_Pct']:.2f}% margin), "
                    f"whereas '{best_camp['Campaign']}' ({int(best_camp['Orders']):,} orders, "
                    f"avg discount {best_camp['Avg_Discount_Pct']:.1f}%) generated "
                    f"₹{best_camp['Contribution_Profit_INR']:,.0f} ({best_camp['Profit_Margin_Pct']:.2f}% margin)."
                ),
                "severity": "warning" if worst_camp["Contribution_Profit_INR"] < 0 else "info",
            }
        )

    # 3. Category return & margin hotspot
    cat_df = compute_segment_summary(df, "Category", margin_denominator)
    if not cat_df.empty:
        high_ret_cat = cat_df.sort_values("Return_Rate_Pct", ascending=False).iloc[0]
        best_margin_cat = cat_df.sort_values("Profit_Margin_Pct", ascending=False).iloc[0]
        insights.append(
            {
                "title": f"Category Return Hotspot: '{high_ret_cat['Category']}'",
                "detail": (
                    f"'{high_ret_cat['Category']}' has the highest return rate at "
                    f"{high_ret_cat['Return_Rate_Pct']:.1f}% (margin {high_ret_cat['Profit_Margin_Pct']:.2f}%, "
                    f"profit ₹{high_ret_cat['Contribution_Profit_INR']:,.0f}), compared with "
                    f"'{best_margin_cat['Category']}' at {best_margin_cat['Profit_Margin_Pct']:.2f}% margin "
                    f"({best_margin_cat['Return_Rate_Pct']:.1f}% return rate)."
                ),
                "severity": "warning" if high_ret_cat["Return_Rate_Pct"] > kpis["return_rate_pct"] * 1.3 else "info",
            }
        )

    # 4. Channel performance
    chan_df = compute_segment_summary(df, "Sales_Channel", margin_denominator)
    if len(chan_df) > 1:
        weak_chan = chan_df.sort_values("Profit_Margin_Pct").iloc[0]
        strong_chan = chan_df.sort_values("Profit_Margin_Pct", ascending=False).iloc[0]
        insights.append(
            {
                "title": f"Channel Mix Impact: '{weak_chan['Sales_Channel']}' Lags",
                "detail": (
                    f"'{weak_chan['Sales_Channel']}' delivers a {weak_chan['Profit_Margin_Pct']:.2f}% margin "
                    f"(return rate {weak_chan['Return_Rate_Pct']:.1f}%, avg discount {weak_chan['Avg_Discount_Pct']:.1f}%), "
                    f"trailing '{strong_chan['Sales_Channel']}' at {strong_chan['Profit_Margin_Pct']:.2f}% margin."
                ),
                "severity": "info",
            }
        )

    # 5. Delivery timeliness & rating / return association
    late_df = df[df["Is_Late"]]
    ontime_df = df[~df["Is_Late"]]
    if not late_df.empty and not ontime_df.empty:
        late_ret = float(late_df["Is_Returned"].mean() * 100.0)
        ontime_ret = float(ontime_df["Is_Returned"].mean() * 100.0)
        late_rating = float(late_df["Customer_Rating"].mean()) if late_df["Customer_Rating"].notna().any() else np.nan
        ontime_rating = float(ontime_df["Customer_Rating"].mean()) if ontime_df["Customer_Rating"].notna().any() else np.nan
        rating_note = ""
        if not np.isnan(late_rating) and not np.isnan(ontime_rating):
            rating_note = f" Average customer rating is {late_rating:.2f} for late orders vs {ontime_rating:.2f} for on-time orders."
        insights.append(
            {
                "title": "Delivery Timeliness Association",
                "detail": (
                    f"{kpis['late_delivery_rate_pct']:.1f}% of orders arrive after the promised delivery window. "
                    f"Late orders show a {late_ret:.1f}% return rate vs {ontime_ret:.1f}% for on-time orders "
                    f"(observed association, not proven causation).{rating_note}"
                ),
                "severity": "warning" if kpis["late_delivery_rate_pct"] > 30 else "info",
            }
        )

    # 6. Top return reason
    ret_only = df[df["Is_Returned"] & df["Return_Reason"].notna()]
    if not ret_only.empty:
        reason_counts = ret_only["Return_Reason"].value_counts()
        top_reason = str(reason_counts.index[0])
        top_share = float(reason_counts.iloc[0] / len(ret_only) * 100.0)
        lost_profit_ret = float(df.loc[df["Is_Returned"], "Contribution_Profit_INR"].sum())
        insights.append(
            {
                "title": f"Leading Return Driver: '{top_reason}'",
                "detail": (
                    f"Returned orders account for ₹{abs(lost_profit_ret):,.0f} in negative contribution "
                    f"(plus ₹{kpis['refunded_sales']:,.0f} in refunded sales). "
                    f"'{top_reason}' is the #1 stated return reason ({top_share:.1f}% of returns)."
                ),
                "severity": "warning",
            }
        )

    return insights


@dataclass
class ScenarioParams:
    """Decision-variable levers for What-If simulation."""

    discount_delta_pp: float = 0.0  # e.g., -5.0 reduces discount by 5 percentage points
    return_reduction_pct: float = 0.0  # e.g., 25.0 reduces return probability by 25%
    cogs_reduction_pct: float = 0.0  # e.g., 5.0 reduces unit cost by 5%
    delivery_cost_reduction_pct: float = 0.0  # e.g., 10.0 reduces delivery cost by 10%
    return_handling_reduction_pct: float = 0.0  # e.g., 15.0 reduces per-return handling cost by 15%
    demand_elasticity: float = 0.0  # optional volume sensitivity to discount reduction


def simulate_scenario(
    df: pd.DataFrame,
    params: ScenarioParams,
    scope_mask: pd.Series | None = None,
    margin_denominator: str = MARGIN_DENOM_NET,
) -> dict[str, Any]:
    """Simulate financial impact of operational and pricing interventions.

    When all parameters are 0.0, this reproduces the exact historical baseline.
    """
    if df.empty:
        empty_kpis = compute_kpis(df, margin_denominator)
        return {"baseline": empty_kpis, "scenario": empty_kpis, "delta": {}}

    baseline = compute_kpis(df, margin_denominator)

    if scope_mask is None:
        mask = np.ones(len(df), dtype=bool)
    else:
        mask = scope_mask.to_numpy(dtype=bool)

    disc_pct = df["Discount_Pct"].to_numpy(dtype=float)
    net_sales = df["Net_Sales_INR"].to_numpy(dtype=float)
    gross_sales = df["Gross_Sales_INR"].to_numpy(dtype=float)
    is_ret = df["Is_Returned"].to_numpy(dtype=float)
    cogs = df["COGS_INR"].to_numpy(dtype=float)
    deliv = df["Delivery_Cost_INR"].to_numpy(dtype=float)
    ret_hand = df["Return_Handling_Cost_INR"].to_numpy(dtype=float)
    orders_w = np.ones(len(df), dtype=float)

    # 1. Discount adjustment (applied only to scoped rows; exact at delta == 0)
    sim_disc_pct = disc_pct.copy()
    sim_net_sales = net_sales.copy()
    if params.discount_delta_pp != 0.0:
        sim_disc_pct[mask] = np.clip(disc_pct[mask] + params.discount_delta_pp, 0.0, 95.0)
        orig_factor = np.maximum(1.0 - disc_pct[mask] / 100.0, 1e-6)
        new_factor = 1.0 - sim_disc_pct[mask] / 100.0
        sim_net_sales[mask] = net_sales[mask] * (new_factor / orig_factor)

        # Optional volume elasticity when discounts are cut (discount_delta_pp < 0)
        if params.demand_elasticity > 0.0:
            price_change_ratio = (new_factor - orig_factor) / orig_factor
            vol_mult = np.maximum(1.0 - params.demand_elasticity * price_change_ratio, 0.2)
            orders_w[mask] = vol_mult

    # 2. Return rate reduction (relative reduction on scoped rows)
    ret_factor = np.ones(len(df), dtype=float)
    ret_factor[mask] = np.clip(1.0 - params.return_reduction_pct / 100.0, 0.0, 2.0)
    sim_ret_prob = np.clip(is_ret * ret_factor, 0.0, 1.0)

    # 3. Cost reductions (multiplicative, avoiding double-counting)
    sim_cogs = cogs.copy()
    sim_cogs[mask] = cogs[mask] * (1.0 - params.cogs_reduction_pct / 100.0)

    sim_deliv = deliv.copy()
    sim_deliv[mask] = deliv[mask] * (1.0 - params.delivery_cost_reduction_pct / 100.0)

    sim_ret_hand = ret_hand.copy()
    sim_ret_hand[mask] = (
        ret_hand[mask]
        * ret_factor[mask]
        * (1.0 - params.return_handling_reduction_pct / 100.0)
    )

    # Apply volume weight
    w_gross = float((gross_sales * orders_w).sum())
    w_net = float((sim_net_sales * orders_w).sum())
    w_realized = float((sim_net_sales * (1.0 - sim_ret_prob) * orders_w).sum())
    w_refunded = w_net - w_realized
    w_disc_amt = w_gross - w_net
    w_cogs = float((sim_cogs * orders_w).sum())
    w_deliv = float((sim_deliv * orders_w).sum())
    w_ret_hand = float((sim_ret_hand * orders_w).sum())
    w_total_cost = w_cogs + w_deliv + w_ret_hand
    w_profit = w_realized - w_total_cost

    denom = w_realized if margin_denominator == MARGIN_DENOM_REALIZED else w_net
    w_margin_pct = (w_profit / denom * 100.0) if denom > 0 else 0.0
    total_orders = float(orders_w.sum())

    scenario = {
        "orders": total_orders,
        "gross_sales": w_gross,
        "discount_amount": w_disc_amt,
        "avg_discount_pct": float(np.average(sim_disc_pct, weights=orders_w)) if total_orders > 0 else 0.0,
        "net_sales": w_net,
        "refunded_sales": w_refunded,
        "realized_net_sales": w_realized,
        "cogs": w_cogs,
        "delivery_cost": w_deliv,
        "return_handling_cost": w_ret_hand,
        "total_cost": w_total_cost,
        "contribution_profit": w_profit,
        "profit_margin_pct": w_margin_pct,
        "return_rate_pct": float(np.average(sim_ret_prob, weights=orders_w) * 100.0) if total_orders > 0 else 0.0,
    }

    delta = {
        "contribution_profit": scenario["contribution_profit"] - baseline["contribution_profit"],
        "profit_margin_pct": scenario["profit_margin_pct"] - baseline["profit_margin_pct"],
        "return_rate_pct": scenario["return_rate_pct"] - baseline["return_rate_pct"],
        "net_sales": scenario["net_sales"] - baseline["net_sales"],
        "realized_net_sales": scenario["realized_net_sales"] - baseline["realized_net_sales"],
        "total_cost": scenario["total_cost"] - baseline["total_cost"],
    }
    return {"baseline": baseline, "scenario": scenario, "delta": delta}


def solve_goal_seek(
    df: pd.DataFrame,
    target_metric: str,
    target_value: float,
    max_discount_cut_pp: float,
    max_return_cut_pct: float,
    max_cogs_cut_pct: float,
    max_delivery_cut_pct: float,
    demand_elasticity: float = 0.0,
    scope_mask: pd.Series | None = None,
    margin_denominator: str = MARGIN_DENOM_NET,
) -> dict[str, Any]:
    """Find feasible intervention levels to hit a target Profit (INR) or Margin (%).

    Distinguishes:
    - 'already_achieved': baseline already meets or exceeds the target.
    - 'feasible': a balanced solution was found within bounds.
    - 'proven_unattainable': even at maximum allowed bounds (with elasticity=0),
      the target exceeds the theoretical ceiling.
    - 'not_found': search did not locate a solution (e.g. due to volume elasticity).
    """
    baseline = compute_kpis(df, margin_denominator)
    base_val = (
        baseline["contribution_profit"]
        if target_metric == "Contribution Profit (INR)"
        else baseline["profit_margin_pct"]
    )

    if base_val >= target_value:
        return {
            "status": "already_achieved",
            "message": "The current baseline already meets or exceeds this target.",
            "baseline_value": base_val,
            "max_achievable_value": base_val,
            "params": ScenarioParams(demand_elasticity=demand_elasticity),
            "result": simulate_scenario(
                df, ScenarioParams(demand_elasticity=demand_elasticity), scope_mask, margin_denominator
            ),
        }

    # Check theoretical upper bound at full intervention limits
    max_params = ScenarioParams(
        discount_delta_pp=-abs(max_discount_cut_pp),
        return_reduction_pct=abs(max_return_cut_pct),
        cogs_reduction_pct=abs(max_cogs_cut_pct),
        delivery_cost_reduction_pct=abs(max_delivery_cut_pct),
        return_handling_reduction_pct=0.0,
        demand_elasticity=demand_elasticity,
    )
    max_res = simulate_scenario(df, max_params, scope_mask, margin_denominator)
    max_val = (
        max_res["scenario"]["contribution_profit"]
        if target_metric == "Contribution Profit (INR)"
        else max_res["scenario"]["profit_margin_pct"]
    )

    if max_val < target_value:
        status = "proven_unattainable" if demand_elasticity == 0.0 else "not_found"
        msg = (
            f"Target ({target_value:,.2f}) is mathematically unattainable within the chosen "
            f"intervention limits; maximum achievable is {max_val:,.2f}."
            if status == "proven_unattainable"
            else f"Search at maximum intervention limits reached {max_val:,.2f}, below target {target_value:,.2f} (under elasticity={demand_elasticity:.2f})."
        )
        return {
            "status": status,
            "message": msg,
            "baseline_value": base_val,
            "max_achievable_value": max_val,
            "params": max_params,
            "result": max_res,
        }

    # Binary search along the proportional ray t in [0, 1] for a balanced solution
    lo, hi = 0.0, 1.0
    best_params = max_params
    best_res = max_res
    for _ in range(32):
        mid = (lo + hi) / 2.0
        p = ScenarioParams(
            discount_delta_pp=-abs(max_discount_cut_pp) * mid,
            return_reduction_pct=abs(max_return_cut_pct) * mid,
            cogs_reduction_pct=abs(max_cogs_cut_pct) * mid,
            delivery_cost_reduction_pct=abs(max_delivery_cut_pct) * mid,
            return_handling_reduction_pct=0.0,
            demand_elasticity=demand_elasticity,
        )
        res = simulate_scenario(df, p, scope_mask, margin_denominator)
        val = (
            res["scenario"]["contribution_profit"]
            if target_metric == "Contribution Profit (INR)"
            else res["scenario"]["profit_margin_pct"]
        )
        if val >= target_value:
            best_params = p
            best_res = res
            hi = mid
        else:
            lo = mid

    return {
        "status": "feasible",
        "message": "Feasible balanced intervention plan found within your limits.",
        "baseline_value": base_val,
        "max_achievable_value": max_val,
        "params": best_params,
        "result": best_res,
    }
