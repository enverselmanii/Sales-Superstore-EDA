import os
import warnings
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

warnings.filterwarnings("ignore")
os.makedirs("images", exist_ok=True)

# Functions for saving and displaying plots 
def _plot(title, filename, xlabel="", ylabel="", kind="bar", data=None, **kwargs):
    if data is not None:
       ax =  data.plot(kind=kind, **kwargs)
    else:
        ax = plt.gca()
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)

    if ax.get_legend() is not None:
        ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1))
    plt.tight_layout()
    
    # Save plot in 'images' folder
    save_path = os.path.join("images", f"{filename}.png")
    plt.savefig(save_path, dpi=300)
    
    plt.show()
    plt.close() # Close the plot after saving it.

# ==========================================
# LOAD & CLEAN DATA
# ==========================================
# Load data
def load_data(path):
    df = pd.read_csv(path)
    print(df.head())
    return df
# Clean data 
def clean_data(df):
    print("Dataset Info:\n", df.info(), "\n", df.describe())
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
    
    df["order_date"] = pd.to_datetime(df["order_date"])
    df["ship_date"] = pd.to_datetime(df["ship_date"])
    
    print("\nMissing values:\n", df.isnull().sum())
    print("\nDuplicates:", df.duplicated().sum())
    
    df = df.dropna().drop_duplicates()
    print(df.info())
    return df
# Save cleaned data
def save_clean_data(df):
    df.to_csv("cleaned_superstore.csv", index=False)
    print("Cleaned data saved")

# ==========================================
# ANALYSIS FUNCTIONS
# ==========================================
# Basic Analysis 
def basic_analysis(df):
    print(f"\nTotal Sales: {df['sales'].sum()}\nTotal Profit: {df['profit'].sum()}")
    print("\nCategory highest profit:\n", df.groupby("category")["profit"].sum().sort_values(ascending=False))
    print("\nCategory highest sales:\n", df.groupby("category")["sales"].sum().sort_values(ascending=False))
    print("\nProduct lowest profit:\n", df.sort_values("profit").head(1)["product_name"])
    print("\nProduct lowest sales:\n", df.sort_values("sales").head(1)["product_name"])
    print("\nRegion highest profit:\n", df.groupby("region")["profit"].sum().nlargest(1))
    print("\nRegion highest sales:\n", df.groupby("region")["sales"].sum().nlargest(1))
    print("\nProfit by ship mode:\n", df.groupby("ship_mode")["profit"].sum().sort_values(ascending=False))
    print("\nProducts with most orders:\n", df.groupby("product_name")["order_id"].count().nlargest(5))
    print("\nCategory orders:\n", df.groupby("category")["order_id"].count())

# Time Series Analysis
def time_series_analysis(df):
    # Monthly Revenue
    # Monthly revenue shows seasonal trends, with some months generating higher sales than others.
    m_rev = df.resample("ME", on="order_date")["sales"].sum()
    m_rev.index = m_rev.index.strftime("%Y-%b") 
    plt.figure(figsize=(12, 5))
    _plot("Monthly Revenue", "monthly_revenue", "Month", "Sales", data=m_rev)

    # Quarterly Revenue
    # Quarterly analysis helps identify the strongest performing periods.
    q_rev = df.resample("QE", on="order_date")["sales"].sum() 
    q_rev.index = q_rev.index.strftime("%Y-%m")
    plt.figure(figsize=(8, 5))
    _plot("Quarterly Revenue", "quarterly_revenue", "Quarter", "Sales", data=q_rev)

    # Monthly Sales vs Profit 
    # Sales and profit trends indicate whether revenue growth is converting into profitability.
    _plot("Monthly Sales vs Profit", "monthly_sales_vs_profit", "Month", "Amount", kind="line", data=df.resample("ME", on="order_date")[["sales", "profit"]].sum(), marker="o")

    # Monthly Orders 
    # Order volume changes over time, showing customer demand patterns.
    plt.figure(figsize=(10, 5))
    _plot("Monthly Number of Orders", "monthly_orders", "Month", "Orders", kind="line", data=df.resample("ME", on="order_date")["order_id"].count(), marker="o")

    # Monthly Discount 
    # Higher discounts should be monitored because they may affect profitability.
    plt.figure(figsize=(10, 5))
    _plot("Monthly Discount", "monthly_discount", "Month", "Discount", kind="line", data=df.groupby(df["order_date"].dt.to_period("M"))["discount"].sum(), marker="o")
# ==========================================

# Analysis functions discount and profit
def discount_profit_analysis(df):
    plt.figure(figsize=(8, 5))
    plt.scatter(df["discount"], df["profit"], alpha=0.5)
    _plot("Discount vs Profit", "discount_vs_profit_scatter", "Discount", "Profit")

    print("Correlation between discount and profit:\n", df[["discount", "profit"]].corr())

    plt.figure(figsize=(6, 4))
    sns.heatmap(df[["discount", "profit"]].corr(), annot=True)
    _plot("Discount and Profit Correlation", "discount_profit_correlation")

    plt.figure(figsize=(8, 5))
    sns.boxplot(x=df["profit"])
    _plot("Profit Distribution", "profit_distribution")
# ==========================================

# Analysis functions category and product
def category_product_analysis(df):
    
    cat_profit = df.groupby("category")["profit"].sum().sort_values(ascending=False)
    print(cat_profit)
    plt.figure(figsize=(10, 6))
    _plot("Category vs Profit", "category_profit", "Category", "Profit", data=cat_profit)

    cat_sales = df.groupby("category")["sales"].sum().sort_values(ascending=False)
    print(cat_sales)
    plt.figure(figsize=(10, 6))
    _plot("Category vs Sales", "category_sales", "Category", "Sales", data=cat_sales)

    print("Sales profit based in category")
    _plot("Sales and Profit by Category", "sales_profit_by_category", "Category", "Amount", data=df.groupby("category")[["sales", "profit"]].sum())

    plt.figure(figsize=(10, 6))
    _plot("Top 10 Products by Sales", "top_10_products_sales", "Sales", "Product Name", data=df.groupby("product_name")["sales"].sum().nlargest(10).sort_values(), kind="barh")

    plt.figure(figsize=(10, 6))
    _plot("Top 10 Least Sold Products", "least_10_products_sales", "Sales", "Product Name", data=df.groupby("product_name")["sales"].sum().nsmallest(10).sort_values(), kind="barh")

    plt.figure(figsize=(10, 6))
    _plot("Top 10 Products by Profit", "top_10_products_profit", "Profit", "Product Name", data=df.groupby("product_name")["profit"].sum().nlargest(10).sort_values(), kind="barh")
# ==========================================

# Analysis functions segment
def segment_analysis(df):
    plt.figure(figsize=(8, 5))
    _plot("Profit by Segment", "profit_by_segment", "Segment", "Profit", data=df.groupby("segment")["profit"].sum())

    plt.figure(figsize=(8, 5))
    df.groupby("segment")["sales"].sum().plot(kind="pie", autopct="%1.1f%%")
    plt.ylabel("")
    _plot("Sales by Customer Segment", "sales_by_segment_pie")

    df.groupby(["segment", "category"])["sales"].sum().unstack().plot(kind="bar", stacked=True, figsize=(8, 5))
    _plot("Sales by Segment and Category", "sales_by_segment_category", "Segment", "Sales")

    df.groupby(["segment", "category"])["profit"].sum().unstack().plot(kind="bar", stacked=True, figsize=(8, 5))
    _plot("Profit by Segment and Category", "profit_by_segment_category", "Segment", "Profit")
# ==========================================

# Analysis functions shipping
def shipping_analysis(df):
    
    pivot = df.pivot_table(index="category", columns="ship_mode", values="order_id", aggfunc="count", fill_value=0)
    plt.figure(figsize=(8, 5))
    sns.heatmap(pivot, annot=True, fmt="d")
    _plot("Orders by Category and Shipping Mode", "orders_by_category_shipmode")
# ==========================================

# Analysis functions furniture
def furniture_analysis(df):
    furniture_df = df[df["category"] == "Furniture"]

    plt.figure(figsize=(8, 5))
    sns.scatterplot(data=furniture_df, x="sales", y="profit")
    _plot("Furniture Sales vs Profit", "furniture_sales_vs_profit")

    plt.figure(figsize=(8, 5))
    sns.scatterplot(data=furniture_df, x="discount", y="profit")
    _plot("Furniture Discount vs Profit", "furniture_discount_vs_profit")
# ==========================================
# Analysis functions region
def region_analysis(df):
    df.groupby("region")[["sales", "profit"]].sum().plot(kind="bar", figsize=(8, 5))
    _plot("Sales and Profit by Region", "sales_profit_by_region", "Region", "Amount")

# ==========================================
# MAIN PROGRAM
# ==========================================
if __name__ == "__main__":
    path = r"C:\Users\enver\OneDrive\Desktop\PythonUshtrime\sales project\samplesuperstore.csv"

    df = clean_data(load_data(path))
    save_clean_data(df)
    basic_analysis(df)
    discount_profit_analysis(df)
    time_series_analysis(df)
    category_product_analysis(df)
    segment_analysis(df)
    shipping_analysis(df)
    furniture_analysis(df)
    region_analysis(df)