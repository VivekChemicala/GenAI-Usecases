"""Step 1 & Step 3a: Data loading, validation, and advanced statistical BI summary."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = [
    "Date",
    "Product",
    "Region",
    "Sales",
    "Customer_Age",
    "Customer_Gender",
    "Customer_Satisfaction",
]

AGE_BINS = [0, 29, 39, 49, 59, 120]
AGE_LABELS = ["18-29", "30-39", "40-49", "50-59", "60+"]


@dataclass
class BusinessSummary:
    """Comprehensive pre-computed statistical and business intelligence summary."""

    row_count: int
    date_min: str
    date_max: str
    overall_stats: dict[str, float]
    yearly_sales: pd.DataFrame
    quarterly_sales: pd.DataFrame
    monthly_sales: pd.DataFrame
    product_summary: pd.DataFrame
    region_summary: pd.DataFrame
    region_product_summary: pd.DataFrame
    age_segment_summary: pd.DataFrame
    gender_summary: pd.DataFrame
    satisfaction_summary: pd.DataFrame
    raw_df: pd.DataFrame

    def to_executive_text(self) -> str:
        """Render a concise executive overview string with key KPIs."""
        s = self.overall_stats
        top_prod = self.product_summary.iloc[0]
        bottom_prod = self.product_summary.iloc[-1]
        top_reg = self.region_summary.iloc[0]
        bottom_reg = self.region_summary.iloc[-1]
        top_age = self.age_segment_summary.sort_values("total_sales", ascending=False).iloc[0]

        lines = [
            f"Dataset Overview (Synthetic Business Sales Data, {self.date_min} to {self.date_max}):",
            f"- Total Transactions: {self.row_count:,}",
            f"- Total Sales Revenue: ${s['total_sales']:,.2f}",
            f"- Mean Sale: ${s['mean_sales']:,.2f} | Median Sale: ${s['median_sales']:,.2f} | Std Dev: ${s['std_sales']:,.2f}",
            f"- Min Sale: ${s['min_sales']:,.2f} | Q1 (25%): ${s['q1_sales']:,.2f} | Q3 (75%): ${s['q3_sales']:,.2f} | Max Sale: ${s['max_sales']:,.2f}",
            f"- Average Customer Age: {s['mean_age']:.1f} years (Median: {s['median_age']:.1f}, Std: {s['std_age']:.1f})",
            f"- Average Customer Satisfaction: {s['mean_satisfaction']:.2f}/5.00 (Median: {s['median_satisfaction']:.2f}, Std: {s['std_satisfaction']:.2f})",
            f"- Top Product: {top_prod['Product']} (${top_prod['total_sales']:,.2f}, {top_prod['revenue_share_pct']:.1f}% share, avg satisfaction {top_prod['avg_satisfaction']:.2f}/5)",
            f"- Lowest Product: {bottom_prod['Product']} (${bottom_prod['total_sales']:,.2f}, {bottom_prod['revenue_share_pct']:.1f}% share, avg satisfaction {bottom_prod['avg_satisfaction']:.2f}/5)",
            f"- Top Region: {top_reg['Region']} (${top_reg['total_sales']:,.2f}, {top_reg['revenue_share_pct']:.1f}% share)",
            f"- Lowest Region: {bottom_reg['Region']} (${bottom_reg['total_sales']:,.2f}, {bottom_reg['revenue_share_pct']:.1f}% share)",
            f"- Top Customer Age Segment: {top_age['Age_Group']} (${top_age['total_sales']:,.2f}, {top_age['revenue_share_pct']:.1f}% share)",
        ]
        return "\n".join(lines)


def load_sales_data(source: Path | str | BinaryIO | pd.DataFrame) -> pd.DataFrame:
    """Load and validate a sales dataset from a CSV path, file-like object, or DataFrame."""
    if isinstance(source, pd.DataFrame):
        df = source.copy()
    else:
        df = pd.read_csv(source)

    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(
            f"Dataset is missing required columns: {missing}. "
            f"Expected columns: {REQUIRED_COLUMNS}"
        )

    df = df.copy()
    df["Date"] = pd.to_datetime(
        df["Date"], format="mixed", utc=True, errors="coerce"
    ).dt.tz_localize(None)
    df = df.dropna(subset=["Date", "Sales"]).reset_index(drop=True)

    df["Sales"] = pd.to_numeric(df["Sales"], errors="coerce")
    df["Customer_Age"] = pd.to_numeric(df["Customer_Age"], errors="coerce")
    df["Customer_Satisfaction"] = pd.to_numeric(df["Customer_Satisfaction"], errors="coerce")
    for cat_col in ("Product", "Region", "Customer_Gender"):
        cleaned = df[cat_col].where(df[cat_col].notna(), "").astype(str).str.strip()
        df[cat_col] = cleaned.replace("", np.nan)
    df = df.dropna(
        subset=["Sales", "Customer_Age", "Customer_Satisfaction", "Product", "Region", "Customer_Gender"]
    ).reset_index(drop=True)

    if df.empty:
        raise ValueError("Dataset contains no valid sales rows after parsing required columns.")

    df["Year"] = df["Date"].dt.year
    df["Quarter"] = df["Date"].dt.to_period("Q").astype(str)
    df["YearMonth"] = df["Date"].dt.to_period("M").astype(str)
    df["Month"] = df["Date"].dt.month
    df["Age_Group"] = pd.cut(
        df["Customer_Age"],
        bins=AGE_BINS,
        labels=AGE_LABELS,
        right=True,
        include_lowest=True,
    ).astype(str)

    df["Satisfaction_Tier"] = pd.cut(
        df["Customer_Satisfaction"],
        bins=[0.0, 2.99, 4.0, 5.01],
        labels=["Low (<3.0)", "Medium (3.0-4.0)", "High (>4.0)"],
        include_lowest=True,
    ).astype(str)

    return df


def compute_business_summary(df: pd.DataFrame) -> BusinessSummary:
    """Compute all required statistical, temporal, product, regional, and demographic metrics."""
    if "YearMonth" not in df.columns or "Age_Group" not in df.columns:
        df = load_sales_data(df)

    total_sales = float(df["Sales"].sum())
    sales_s = df["Sales"]

    overall_stats: dict[str, float] = {
        "total_sales": round(total_sales, 2),
        "mean_sales": round(float(sales_s.mean()), 2),
        "median_sales": round(float(sales_s.median()), 2),
        "std_sales": round(float(sales_s.std(ddof=1)), 2),
        "min_sales": round(float(sales_s.min()), 2),
        "max_sales": round(float(sales_s.max()), 2),
        "q1_sales": round(float(sales_s.quantile(0.25)), 2),
        "q3_sales": round(float(sales_s.quantile(0.75)), 2),
        "iqr_sales": round(float(sales_s.quantile(0.75) - sales_s.quantile(0.25)), 2),
        "mean_age": round(float(df["Customer_Age"].mean()), 2),
        "median_age": round(float(df["Customer_Age"].median()), 2),
        "std_age": round(float(df["Customer_Age"].std(ddof=1)), 2),
        "mean_satisfaction": round(float(df["Customer_Satisfaction"].mean()), 2),
        "median_satisfaction": round(float(df["Customer_Satisfaction"].median()), 2),
        "std_satisfaction": round(float(df["Customer_Satisfaction"].std(ddof=1)), 2),
    }

    # Yearly sales + YoY growth
    yearly = (
        df.groupby("Year", as_index=False)
        .agg(
            total_sales=("Sales", "sum"),
            transactions=("Sales", "count"),
            mean_sales=("Sales", "mean"),
            median_sales=("Sales", "median"),
            std_sales=("Sales", "std"),
            avg_satisfaction=("Customer_Satisfaction", "mean"),
        )
        .sort_values("Year")
        .reset_index(drop=True)
    )
    yearly["yoy_growth_pct"] = yearly["total_sales"].pct_change() * 100.0

    # Quarterly sales
    quarterly = (
        df.groupby("Quarter", as_index=False)
        .agg(
            total_sales=("Sales", "sum"),
            transactions=("Sales", "count"),
            mean_sales=("Sales", "mean"),
            median_sales=("Sales", "median"),
        )
        .sort_values("Quarter")
        .reset_index(drop=True)
    )

    # Monthly sales
    monthly = (
        df.groupby("YearMonth", as_index=False)
        .agg(
            total_sales=("Sales", "sum"),
            transactions=("Sales", "count"),
            mean_sales=("Sales", "mean"),
            median_sales=("Sales", "median"),
            avg_satisfaction=("Customer_Satisfaction", "mean"),
        )
        .sort_values("YearMonth")
        .reset_index(drop=True)
    )
    monthly["rolling_3m_sales"] = monthly["total_sales"].rolling(window=3, min_periods=1).mean()

    # Product summary
    product = (
        df.groupby("Product", as_index=False)
        .agg(
            total_sales=("Sales", "sum"),
            transactions=("Sales", "count"),
            mean_sales=("Sales", "mean"),
            median_sales=("Sales", "median"),
            std_sales=("Sales", "std"),
            avg_satisfaction=("Customer_Satisfaction", "mean"),
            avg_age=("Customer_Age", "mean"),
        )
        .sort_values("total_sales", ascending=False)
        .reset_index(drop=True)
    )
    product["revenue_share_pct"] = (product["total_sales"] / total_sales) * 100.0 if total_sales != 0.0 else 0.0

    # Regional summary
    region = (
        df.groupby("Region", as_index=False)
        .agg(
            total_sales=("Sales", "sum"),
            transactions=("Sales", "count"),
            mean_sales=("Sales", "mean"),
            median_sales=("Sales", "median"),
            std_sales=("Sales", "std"),
            avg_satisfaction=("Customer_Satisfaction", "mean"),
            avg_age=("Customer_Age", "mean"),
        )
        .sort_values("total_sales", ascending=False)
        .reset_index(drop=True)
    )
    region["revenue_share_pct"] = (region["total_sales"] / total_sales) * 100.0 if total_sales != 0.0 else 0.0

    # Region x Product breakdown
    region_product = (
        df.groupby(["Region", "Product"], as_index=False)
        .agg(
            total_sales=("Sales", "sum"),
            transactions=("Sales", "count"),
            mean_sales=("Sales", "mean"),
            avg_satisfaction=("Customer_Satisfaction", "mean"),
        )
        .sort_values(["Region", "total_sales"], ascending=[True, False])
        .reset_index(drop=True)
    )

    # Customer Age segmentation
    age_seg = (
        df.groupby("Age_Group", as_index=False)
        .agg(
            total_sales=("Sales", "sum"),
            transactions=("Sales", "count"),
            mean_sales=("Sales", "mean"),
            median_sales=("Sales", "median"),
            std_sales=("Sales", "std"),
            avg_satisfaction=("Customer_Satisfaction", "mean"),
        )
        .reset_index(drop=True)
    )
    age_seg["revenue_share_pct"] = (age_seg["total_sales"] / total_sales) * 100.0 if total_sales != 0.0 else 0.0
    age_order = {label: i for i, label in enumerate(AGE_LABELS)}
    age_seg = age_seg.sort_values("Age_Group", key=lambda s: s.map(age_order)).reset_index(drop=True)

    # Gender segmentation
    gender = (
        df.groupby("Customer_Gender", as_index=False)
        .agg(
            total_sales=("Sales", "sum"),
            transactions=("Sales", "count"),
            mean_sales=("Sales", "mean"),
            median_sales=("Sales", "median"),
            avg_satisfaction=("Customer_Satisfaction", "mean"),
        )
        .sort_values("total_sales", ascending=False)
        .reset_index(drop=True)
    )
    gender["revenue_share_pct"] = (gender["total_sales"] / total_sales) * 100.0 if total_sales != 0.0 else 0.0

    # Satisfaction tier segmentation
    sat = (
        df.groupby("Satisfaction_Tier", as_index=False)
        .agg(
            total_sales=("Sales", "sum"),
            transactions=("Sales", "count"),
            mean_sales=("Sales", "mean"),
            avg_age=("Customer_Age", "mean"),
        )
        .reset_index(drop=True)
    )
    sat["revenue_share_pct"] = (sat["total_sales"] / total_sales) * 100.0 if total_sales != 0.0 else 0.0

    return BusinessSummary(
        row_count=len(df),
        date_min=df["Date"].min().strftime("%Y-%m-%d"),
        date_max=df["Date"].max().strftime("%Y-%m-%d"),
        overall_stats=overall_stats,
        yearly_sales=yearly,
        quarterly_sales=quarterly,
        monthly_sales=monthly,
        product_summary=product,
        region_summary=region,
        region_product_summary=region_product,
        age_segment_summary=age_seg,
        gender_summary=gender,
        satisfaction_summary=sat,
        raw_df=df,
    )


def format_stats_table(df: pd.DataFrame, float_cols: list[str] | None = None) -> list[dict[str, Any]]:
    """Round float columns cleanly for display or serialization."""
    out = df.copy()
    cols = float_cols or out.select_dtypes(include=[np.number]).columns.tolist()
    for c in cols:
        if c in out.columns:
            out[c] = out[c].round(2)
    return out.to_dict(orient="records")
