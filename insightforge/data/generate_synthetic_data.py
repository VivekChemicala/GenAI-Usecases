"""Generate a clearly-labeled synthetic sales dataset for InsightForge.

Schema matches the InsightForge BI Capstone columns:
    Date, Product, Region, Sales, Customer_Age, Customer_Gender, Customer_Satisfaction
"""

from pathlib import Path
import numpy as np
import pandas as pd


def generate_synthetic_sales_data(
    n_rows: int = 2500,
    seed: int = 42,
    output_path: Path | None = None,
) -> pd.DataFrame:
    """Create a reproducible synthetic business sales dataset."""
    rng = np.random.default_rng(seed)

    dates = pd.date_range("2022-01-01", "2024-12-31", freq="D")
    sampled_dates = pd.to_datetime(rng.choice(dates, size=n_rows, replace=True))

    products = ["Widget A", "Widget B", "Widget C", "Widget D"]
    product_probs = [0.32, 0.28, 0.22, 0.18]
    product_base = {
        "Widget A": 620.0,
        "Widget B": 510.0,
        "Widget C": 440.0,
        "Widget D": 360.0,
    }

    regions = ["North", "South", "East", "West"]
    region_probs = [0.30, 0.24, 0.25, 0.21]
    region_mult = {
        "North": 1.15,
        "East": 1.05,
        "West": 0.96,
        "South": 0.88,
    }

    genders = ["Female", "Male", "Non-Binary"]
    gender_probs = [0.49, 0.48, 0.03]

    chosen_products = rng.choice(products, size=n_rows, p=product_probs)
    chosen_regions = rng.choice(regions, size=n_rows, p=region_probs)
    chosen_genders = rng.choice(genders, size=n_rows, p=gender_probs)

    ages = np.clip(rng.normal(loc=39, scale=12, size=n_rows).round().astype(int), 18, 72)

    months = sampled_dates.month.to_numpy()
    years = sampled_dates.year.to_numpy()
    seasonal = 1.0 + 0.18 * np.sin((months - 3) * np.pi / 6.0)
    seasonal = np.where(months >= 11, seasonal + 0.15, seasonal)
    yoy_growth = np.where(years == 2022, 0.92, np.where(years == 2023, 1.02, 1.14))

    base_sales = np.array([product_base[p] for p in chosen_products])
    reg_factor = np.array([region_mult[r] for r in chosen_regions])
    age_factor = np.where((ages >= 30) & (ages <= 50), 1.10, 0.95)
    noise = rng.normal(loc=1.0, scale=0.18, size=n_rows)

    sales = np.clip(base_sales * reg_factor * seasonal * yoy_growth * age_factor * noise, 50.0, 2500.0)
    sales = np.round(sales, 2)

    sat_base = np.array(
        [
            {"Widget A": 4.2, "Widget B": 3.9, "Widget C": 3.6, "Widget D": 3.3}[p]
            for p in chosen_products
        ]
    )
    satisfaction = np.clip(sat_base + rng.normal(0.0, 0.65, size=n_rows), 1.0, 5.0)
    satisfaction = np.round(satisfaction, 2)

    df = pd.DataFrame(
        {
            "Date": sampled_dates,
            "Product": chosen_products,
            "Region": chosen_regions,
            "Sales": sales,
            "Customer_Age": ages,
            "Customer_Gender": chosen_genders,
            "Customer_Satisfaction": satisfaction,
        }
    )
    df = df.sort_values("Date").reset_index(drop=True)
    df["Date"] = df["Date"].dt.strftime("%Y-%m-%d")

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)

    return df


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "sales_data.csv"
    df = generate_synthetic_sales_data(output_path=out)
    print(f"Generated synthetic dataset: {out} ({len(df)} rows)")
