"""Step 7b: Interactive BI visualizations using Plotly."""

from __future__ import annotations

import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from insightforge.data_processor import BusinessSummary


def plot_sales_trends(summary: BusinessSummary) -> go.Figure:
    """Monthly sales trend with 3-month moving average."""
    monthly = summary.monthly_sales
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=monthly["YearMonth"],
            y=monthly["total_sales"],
            name="Monthly Sales",
            marker_color="#4C78A8",
            opacity=0.65,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=monthly["YearMonth"],
            y=monthly["rolling_3m_sales"],
            mode="lines+markers",
            name="3-Month Moving Avg",
            line=dict(color="#E45756", width=3),
        )
    )
    fig.update_layout(
        title="Monthly Sales Revenue & 3-Month Moving Average",
        xaxis_title="Month",
        yaxis_title="Total Sales ($)",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=40, r=20, t=60, b=40),
    )
    return fig


def plot_yearly_sales(summary: BusinessSummary) -> go.Figure:
    """Annual sales bar chart with YoY growth annotations."""
    yearly = summary.yearly_sales.copy()
    yearly["Year_Str"] = yearly["Year"].astype(str)
    labels = [
        f"${row['total_sales']:,.0f}"
        + (f" ({row['yoy_growth_pct']:+.1f}%)" if row["yoy_growth_pct"] == row["yoy_growth_pct"] else "")
        for _, row in yearly.iterrows()
    ]
    fig = go.Figure(
        go.Bar(
            x=yearly["Year_Str"],
            y=yearly["total_sales"],
            text=labels,
            textposition="outside",
            marker_color="#2E86AB",
        )
    )
    fig.update_layout(
        title="Annual Sales Performance & YoY Growth",
        xaxis_title="Year",
        yaxis_title="Total Sales ($)",
        margin=dict(l=40, r=20, t=60, b=40),
    )
    return fig


def plot_product_performance(summary: BusinessSummary) -> go.Figure:
    """Product total revenue vs average customer satisfaction dual-axis chart."""
    prod = summary.product_summary
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(
            x=prod["Product"],
            y=prod["total_sales"],
            name="Total Sales ($)",
            marker_color="#4C78A8",
            text=[f"${v:,.0f}" for v in prod["total_sales"]],
            textposition="outside",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=prod["Product"],
            y=prod["avg_satisfaction"],
            name="Avg Satisfaction (1-5)",
            mode="lines+markers+text",
            text=[f"{v:.2f}" for v in prod["avg_satisfaction"]],
            textposition="top center",
            line=dict(color="#F58518", width=3),
            marker=dict(size=10),
        ),
        secondary_y=True,
    )
    fig.update_layout(
        title="Product Performance: Total Revenue vs. Customer Satisfaction",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=40, r=40, t=60, b=40),
    )
    fig.update_yaxes(title_text="Total Sales ($)", secondary_y=False)
    fig.update_yaxes(title_text="Avg Satisfaction (1-5)", range=[1, 5.2], secondary_y=True)
    return fig


def plot_regional_analysis(summary: BusinessSummary) -> go.Figure:
    """Regional sales comparison bar chart."""
    reg = summary.region_summary
    fig = px.bar(
        reg,
        x="Region",
        y="total_sales",
        color="Region",
        text=reg["revenue_share_pct"].map(lambda p: f"{p:.1f}%"),
        title="Total Sales Revenue by Region",
        labels={"total_sales": "Total Sales ($)"},
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(showlegend=False, margin=dict(l=40, r=20, t=60, b=40))
    return fig


def plot_region_product_heatmap(summary: BusinessSummary) -> go.Figure:
    """Region x Product sales heatmap."""
    pivot = summary.region_product_summary.pivot(
        index="Region", columns="Product", values="total_sales"
    ).fillna(0.0)
    fig = px.imshow(
        pivot,
        text_auto="$,.0f",
        color_continuous_scale="Blues",
        aspect="auto",
        title="Region × Product Revenue Matrix ($)",
    )
    fig.update_layout(margin=dict(l=40, r=20, t=60, b=40))
    return fig


def plot_customer_age_segmentation(summary: BusinessSummary) -> go.Figure:
    """Customer segmentation by age bracket (revenue + avg sale)."""
    age = summary.age_segment_summary
    fig = px.bar(
        age,
        x="Age_Group",
        y="total_sales",
        color="avg_satisfaction",
        color_continuous_scale="Teal",
        text=age["revenue_share_pct"].map(lambda p: f"{p:.1f}%"),
        title="Customer Segmentation by Age Group (Color = Avg Satisfaction)",
        labels={
            "Age_Group": "Age Group",
            "total_sales": "Total Sales ($)",
            "avg_satisfaction": "Avg Satisfaction",
        },
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(margin=dict(l=40, r=20, t=60, b=40))
    return fig


def plot_gender_and_satisfaction(summary: BusinessSummary) -> go.Figure:
    """Gender revenue share and satisfaction distribution."""
    gen = summary.gender_summary
    fig = px.pie(
        gen,
        names="Customer_Gender",
        values="total_sales",
        hole=0.45,
        title="Sales Revenue Share by Customer Gender",
    )
    fig.update_traces(textinfo="label+percent")
    fig.update_layout(margin=dict(l=20, r=20, t=60, b=20))
    return fig
