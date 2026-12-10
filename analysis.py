import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

sns.set_theme(style="whitegrid", palette="Set2")
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

MONTH_ORDER = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
               "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
SLA_ORDER = ["Early", "On-Time", "Delayed", "Critical"]

def run_analysis():
    df = pd.read_csv(os.path.join("data", "logistics_data.csv"))
    df["Month"] = pd.Categorical(df["Month"], categories=MONTH_ORDER, ordered=True)
    df["SLA_Status"] = pd.Categorical(df["SLA_Status"], categories=SLA_ORDER, ordered=True)

    # 01. Bar Chart: Average Delivery Time by Hub City
    plt.figure(figsize=(8, 5))
    avg_hub = df.groupby("Hub_City")["Delivery_Time_Hrs"].mean().sort_values(ascending=False)
    sns.barplot(x=avg_hub.index, y=avg_hub.values, hue=avg_hub.index, legend=False)
    plt.title("Average Delivery Time (Hours) by Hub City")
    plt.ylabel("Avg Delivery Time (Hrs)")
    plt.xlabel("Hub City")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "01_bar_avg_delivery.png"), dpi=150)
    plt.close()

    # 02. Box Plot: Delivery Time Distribution & Outliers by Hub
    plt.figure(figsize=(9, 5))
    sns.boxplot(data=df, x="Hub_City", y="Delivery_Time_Hrs", hue="Hub_City", legend=False)
    plt.title("Delivery Time Distribution & Outliers by Hub City")
    plt.ylabel("Delivery Time (Hrs)")
    plt.xlabel("Hub City")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "02_box_delivery.png"), dpi=150)
    plt.close()

    # 03. Line Trend: Monthly Delivery Time Trend Across Hubs
    plt.figure(figsize=(10, 5))
    monthly_hub = df.groupby(["Month", "Hub_City"], observed=False)["Delivery_Time_Hrs"].mean().reset_index()
    sns.lineplot(data=monthly_hub, x="Month", y="Delivery_Time_Hrs", hue="Hub_City", marker="o")
    plt.title("Monthly Delivery Time Trend Across Hubs")
    plt.ylabel("Avg Delivery Time (Hrs)")
    plt.xlabel("Month")
    plt.legend(title="Hub City", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "03_line_trend.png"), dpi=150)
    plt.close()

    # 04. Correlation Heatmap: Numeric Predictors vs Delivery Time
    plt.figure(figsize=(8, 6))
    num_cols = [
        "Distance_km", "Package_Weight_kg", "Traffic_Index",
        "Warehouse_Dispatch_hrs", "Weather_Severity", "Delivery_Time_Hrs"
    ]
    corr = df[num_cols].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1)
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "04_heatmap_correlation.png"), dpi=150)
    plt.close()

    # 05. 2D Pivot Heatmap: Hub City x Month Avg Delivery Time
    plt.figure(figsize=(11, 5))
    pivot_tbl = df.pivot_table(
        index="Hub_City", columns="Month", values="Delivery_Time_Hrs", aggfunc="mean", observed=False
    )
    sns.heatmap(pivot_tbl, annot=True, fmt=".1f", cmap="YlOrRd")
    plt.title("Heatmap: Average Delivery Time (Hrs) by Hub & Month")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "05_heatmap_hub_month.png"), dpi=150)
    plt.close()

    # 06. Histogram: Overall Delivery Time Frequency Distribution
    plt.figure(figsize=(8, 5))
    sns.histplot(df["Delivery_Time_Hrs"], bins=35, kde=True, color="#2b7bba")
    plt.axvline(df["Delivery_Time_Hrs"].mean(), color="red", linestyle="--", label=f"Mean: {df['Delivery_Time_Hrs'].mean():.1f} hrs")
    plt.title("Distribution of Total Delivery Time (Hours)")
    plt.xlabel("Delivery Time (Hrs)")
    plt.ylabel("Shipment Count")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "06_histogram.png"), dpi=150)
    plt.close()

    # 07. Pie Chart: Overall SLA Status Breakdown
    plt.figure(figsize=(6, 6))
    sla_counts = df["SLA_Status"].value_counts().reindex(SLA_ORDER)
    colors = ["#4caf50", "#2196f3", "#ff9800", "#f44336"]
    plt.pie(sla_counts, labels=sla_counts.index, autopct="%1.1f%%", startangle=140, colors=colors)
    plt.title("Overall Shipment SLA Status Share")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "07_pie_category.png"), dpi=150)
    plt.close()

    # 08. Stacked Bar Chart: SLA Status Composition by Hub City
    ct = pd.crosstab(df["Hub_City"], df["SLA_Status"], normalize="index") * 100
    ct = ct[SLA_ORDER]
    ax = ct.plot(kind="bar", stacked=True, figsize=(9, 5), color=colors)
    plt.title("SLA Status Percentage Composition by Hub City")
    plt.ylabel("Percentage of Shipments (%)")
    plt.xlabel("Hub City")
    plt.xticks(rotation=0)
    plt.legend(title="SLA Status", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "08_stacked_category.png"), dpi=150)
    plt.close()

    # 09. Single-Feature Regression: Distance vs Delivery Time
    plt.figure(figsize=(8, 5))
    sample_df = df.sample(n=1200, random_state=42)
    sns.regplot(
        data=sample_df, x="Distance_km", y="Delivery_Time_Hrs",
        scatter_kws={"alpha": 0.35, "s": 20}, line_kws={"color": "darkred"}
    )
    plt.title("Linear Regression Fit: Shipment Distance vs Delivery Time")
    plt.xlabel("Distance (km)")
    plt.ylabel("Delivery Time (Hrs)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "09_regression_distance.png"), dpi=150)
    plt.close()

    # 10. Pairplot: Key Operational Variables
    pair_cols = ["Distance_km", "Traffic_Index", "Warehouse_Dispatch_hrs", "Delivery_Time_Hrs", "SLA_Status"]
    pair_sample = df[pair_cols].sample(n=600, random_state=42)
    g = sns.pairplot(pair_sample, hue="SLA_Status", palette=dict(zip(SLA_ORDER, colors)), corner=True)
    g.fig.suptitle("Pairplot of Key Logistics Predictors", y=1.02)
    g.savefig(os.path.join(OUTPUT_DIR, "10_pairplot.png"), dpi=120)
    plt.close()

    # Multiple Linear Regression Modeling
    features = [
        "Distance_km", "Package_Weight_kg", "Traffic_Index",
        "Warehouse_Dispatch_hrs", "Weather_Severity"
    ]
    X = df[features]
    y = df["Delivery_Time_Hrs"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    print(f"Model Metrics -> R2: {r2:.4f} | MAE: {mae:.2f} hrs | RMSE: {rmse:.2f} hrs")

    # 11. Actual vs Predicted Scatter Plot
    plt.figure(figsize=(7, 6))
    plt.scatter(y_test[:800], y_pred[:800], alpha=0.4, color="#1f77b4", edgecolors="none")
    lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
    plt.plot(lims, lims, "r--", lw=2, label="Ideal Fit (y = x)")
    plt.title(f"Actual vs Predicted Delivery Time (R² = {r2:.3f})")
    plt.xlabel("Actual Delivery Time (Hrs)")
    plt.ylabel("Predicted Delivery Time (Hrs)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "11_actual_vs_pred.png"), dpi=150)
    plt.close()

    # 12. Feature Coefficients Bar Chart
    plt.figure(figsize=(8, 4.5))
    coef_df = pd.DataFrame({"Feature": features, "Coefficient": model.coef_}).sort_values("Coefficient")
    sns.barplot(data=coef_df, x="Coefficient", y="Feature", hue="Feature", legend=False)
    plt.title("Multiple Linear Regression Feature Coefficients")
    plt.xlabel("Impact on Delivery Time (Hours per Unit Increase)")
    plt.ylabel("Predictor Feature")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "12_coefficients.png"), dpi=150)
    plt.close()

    print("All 12 plots saved successfully to outputs/.")

if __name__ == "__main__":
    run_analysis()