# ============================================================
# WEEK 2: SALES DATA ANALYSIS USING PYTHON
# Dataset: 200 Automatically Generated Sales Records
# Libraries: NumPy, Pandas, Matplotlib
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output"

OUTPUT_DIR.mkdir(exist_ok=True)

# Reproducible random data
np.random.seed(42)


# ============================================================
# 2. GENERATE 200 SALES RECORDS
# ============================================================

def generate_sales_data():

    print("\nGenerating 200 sales records...")

    products = {
        "Laptop": 50000,
        "Mobile": 15000,
        "Tablet": 20000,
        "Headphones": 2000,
        "Keyboard": 1500,
        "Smartwatch": 5000,
        "Monitor": 12000,
        "Mouse": 800
    }

    cities = [
        "Ranchi",
        "Patna",
        "Delhi",
        "Mumbai",
        "Kolkata",
        "Bangalore",
        "Hyderabad",
        "Chennai"
    ]

    product_names = list(products.keys())

    # Generate 200 records
    records = 200

    dates = pd.to_datetime(
        np.random.choice(
            pd.date_range("2025-01-01", "2025-12-31"),
            records
        )
    )

    selected_products = np.random.choice(
        product_names,
        records
    )

    selected_cities = np.random.choice(
        cities,
        records
    )

    quantities = np.random.randint(
        1, 11, records
    )

    unit_prices = [
        products[product]
        for product in selected_products
    ]

    # Generate revenue with small random variation
    sales = [
        quantity * price
        for quantity, price in zip(
            quantities, unit_prices
        )
    ]

    df = pd.DataFrame({

        "Order_ID": range(1001, 1001 + records),

        "Date": dates,

        "Product": selected_products,

        "City": selected_cities,

        "Quantity": quantities,

        "Unit_Price": unit_prices,

        "Sales": sales

    })

    # Introduce a few missing text values
    # to demonstrate data cleaning

    df.loc[5, "City"] = np.nan
    df.loc[15, "Product"] = np.nan
    df.loc[35, "City"] = np.nan
    df.loc[55, "Product"] = np.nan

    print("200 records generated successfully!")

    return df


# ============================================================
# 3. DATA CLEANING
# ============================================================

def clean_data(df):

    print("\n========== DATA CLEANING ==========")

    print("Original records:", len(df))

    print("\nMissing values before cleaning:")

    print(df.isnull().sum())

    # Remove duplicate records
    df = df.drop_duplicates(
        subset="Order_ID"
    )

    # Convert date column
    df["Date"] = pd.to_datetime(
        df["Date"],
        errors="coerce"
    )

    # Convert numerical columns
    for column in ["Quantity", "Unit_Price", "Sales"]:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    # Remove invalid records
    df = df.dropna(
        subset=["Date", "Quantity", "Unit_Price", "Sales"]
    )

    # Fill missing categorical values
    df["Product"] = df["Product"].fillna("Unknown")
    df["City"] = df["City"].fillna("Unknown")

    # Remove invalid negative values
    df = df[
        (df["Quantity"] >= 0) &
        (df["Unit_Price"] >= 0) &
        (df["Sales"] >= 0)
    ]

    print("\nMissing values after cleaning:")

    print(df.isnull().sum())

    print("\nCleaned records:", len(df))

    return df


# ============================================================
# 4. GENERAL SALES SUMMARY
# ============================================================

def sales_summary(df):

    print("\n========== SALES SUMMARY ==========")

    total_revenue = df["Sales"].sum()

    average_sales = df["Sales"].mean()

    highest_sale = df["Sales"].max()

    lowest_sale = df["Sales"].min()

    total_orders = df["Order_ID"].nunique()

    total_units = df["Quantity"].sum()

    print(f"Total Revenue  : Rs. {total_revenue:,.2f}")

    print(f"Average Sales  : Rs. {average_sales:,.2f}")

    print(f"Highest Sale   : Rs. {highest_sale:,.2f}")

    print(f"Lowest Sale    : Rs. {lowest_sale:,.2f}")

    print(f"Total Orders   : {total_orders}")

    print(f"Total Units    : {total_units}")

    summary = {

        "Total Revenue": total_revenue,

        "Average Sales": average_sales,

        "Highest Sale": highest_sale,

        "Lowest Sale": lowest_sale,

        "Total Orders": total_orders,

        "Total Units Sold": total_units

    }

    return summary


# ============================================================
# 5. MONTHLY SALES ANALYSIS
# ============================================================

def monthly_analysis(df):

    print("\n========== MONTHLY SALES ANALYSIS ==========")

    monthly_sales = (

        df.groupby(df["Date"].dt.to_period("M"))["Sales"]

        .sum()

    )

    print(monthly_sales.to_string())

    best_month = monthly_sales.idxmax()

    print("\nBest Sales Month:", best_month)

    print(
        "Revenue:",
        f"Rs. {monthly_sales.max():,.2f}"
    )

    return monthly_sales


# ============================================================
# 6. PRODUCT PERFORMANCE ANALYSIS
# ============================================================

def product_analysis(df):

    print("\n========== PRODUCT ANALYSIS ==========")

    product_sales = (

        df.groupby("Product")

        .agg({

            "Sales": "sum",

            "Quantity": "sum"

        })

        .sort_values(
            by="Sales",
            ascending=False
        )

    )

    print("\nProduct Performance:")

    print(product_sales.to_string())

    best_product = product_sales["Sales"].idxmax()

    print("\nHighest Revenue Product:", best_product)

    return product_sales


# ============================================================
# 7. CITY-WISE SALES ANALYSIS
# ============================================================

def city_analysis(df):

    print("\n========== CITY-WISE ANALYSIS ==========")

    city_sales = (

        df.groupby("City")["Sales"]

        .sum()

        .sort_values(ascending=False)

    )

    print(city_sales.to_string())

    best_city = city_sales.idxmax()

    print("\nTop Performing City:", best_city)

    return city_sales


# ============================================================
# 8. DATA VISUALIZATION
# ============================================================

def create_charts(
    monthly_sales,
    product_sales,
    city_sales
):

    print("\n========== GENERATING CHARTS ==========")

    # --------------------------------------------------------
    # CHART 1: MONTHLY SALES TREND
    # --------------------------------------------------------

    plt.figure(figsize=(10, 5))

    plt.plot(

        monthly_sales.index.astype(str),

        monthly_sales.values,

        marker="o",

        linewidth=2

    )

    plt.title("Monthly Sales Trend - 2025")

    plt.xlabel("Month")

    plt.ylabel("Revenue (Rs.)")

    plt.xticks(rotation=45)

    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "monthly_sales.png"
    )

    # --------------------------------------------------------
    # CHART 2: PRODUCT PERFORMANCE
    # --------------------------------------------------------

    plt.figure(figsize=(10, 5))

    plt.bar(

        product_sales.index,

        product_sales["Sales"]

    )

    plt.title("Product-Wise Revenue Analysis")

    plt.xlabel("Products")

    plt.ylabel("Revenue (Rs.)")

    plt.xticks(rotation=35)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "product_sales.png"
    )

    # --------------------------------------------------------
    # CHART 3: CITY-WISE SALES
    # --------------------------------------------------------

    plt.figure(figsize=(10, 5))

    plt.bar(

        city_sales.index,

        city_sales.values

    )

    plt.title("City-Wise Sales Analysis")

    plt.xlabel("Cities")

    plt.ylabel("Revenue (Rs.)")

    plt.xticks(rotation=35)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "city_sales.png"
    )

    # Display all charts
    plt.show()

    plt.close("all")

    print("Charts generated successfully!")


# ============================================================
# 9. EXPORT REPORTS
# ============================================================

def export_reports(
    df,
    summary,
    monthly_sales,
    product_sales,
    city_sales
):

    print("\n========== EXPORTING REPORTS ==========")

    # Export generated dataset
    df.to_csv(
        OUTPUT_DIR / "sales_dataset_200.csv",
        index=False
    )

    # Export summary
    pd.DataFrame(
        [summary]
    ).to_csv(
        OUTPUT_DIR / "sales_summary.csv",
        index=False
    )

    # Export monthly sales
    monthly_sales.to_csv(
        OUTPUT_DIR / "monthly_sales.csv"
    )

    # Export product performance
    product_sales.to_csv(
        OUTPUT_DIR / "product_analysis.csv"
    )

    # Export city performance
    city_sales.to_csv(
        OUTPUT_DIR / "city_analysis.csv"
    )

    print("All reports exported successfully!")


# ============================================================
# 10. MAIN FUNCTION
# ============================================================

def main():

    print("\n" + "=" * 60)

    print("          SALES DATA ANALYSIS SYSTEM")

    print("=" * 60)

    # Step 1: Generate data
    df = generate_sales_data()

    # Step 2: Clean data
    df = clean_data(df)

    if df.empty:

        print("No valid data available!")

        return

    # Step 3: General summary
    summary = sales_summary(df)

    # Step 4: Monthly analysis
    monthly_sales = monthly_analysis(df)

    # Step 5: Product analysis
    product_sales = product_analysis(df)

    # Step 6: City analysis
    city_sales = city_analysis(df)

    # Step 7: Generate charts
    create_charts(
        monthly_sales,
        product_sales,
        city_sales
    )

    # Step 8: Export reports
    export_reports(
        df,
        summary,
        monthly_sales,
        product_sales,
        city_sales
    )

    print("\n" + "=" * 60)

    print("       SALES ANALYSIS COMPLETED SUCCESSFULLY!")

    print("=" * 60)

    print("\nTotal Records Analyzed:", len(df))

    print("Output Folder:", OUTPUT_DIR)

    print("\nThank you for using Sales Data Analysis System!")


# ============================================================
# 11. PROGRAM EXECUTION
# ============================================================

if __name__ == "__main__":

    main()