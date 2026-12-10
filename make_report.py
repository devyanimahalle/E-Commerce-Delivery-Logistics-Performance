import os
import pandas as pd
from docx import Document
from docx.shared import Inches

def build_report():
    df = pd.read_csv(os.path.join("data", "logistics_data.csv"))
    doc = Document()

    doc.add_heading("E-Commerce Delivery & Logistics Performance Report", level=0)
    doc.add_paragraph(
        f"Automated analytics summary across {len(df):,} e-commerce shipments covering "
        f"{df['Hub_City'].nunique()} regional hubs and 12 months."
    )

    # Summary Statistics Table
    doc.add_heading("1. Key Operational Metrics by Hub", level=1)
    summary = df.groupby("Hub_City").agg(
        Shipments=("Shipment_ID", "count"),
        Avg_Delivery_Hrs=("Delivery_Time_Hrs", "mean"),
        Avg_Distance_km=("Distance_km", "mean"),
        Avg_Dispatch_Hrs=("Warehouse_Dispatch_hrs", "mean")
    ).reset_index()

    table = doc.add_table(rows=1, cols=len(summary.columns))
    table.style = "Light Grid Accent 1"
    for idx, col_name in enumerate(summary.columns):
        table.rows[0].cells[idx].text = col_name.replace("_", " ")

    for _, row in summary.iterrows():
        cells = table.add_row().cells
        cells[0].text = str(row["Hub_City"])
        cells[1].text = f"{int(row['Shipments']):,}"
        cells[2].text = f"{row['Avg_Delivery_Hrs']:.2f}"
        cells[3].text = f"{row['Avg_Distance_km']:.1f}"
        cells[4].text = f"{row['Avg_Dispatch_Hrs']:.2f}"

    # Embed All 12 Generated Visualizations
    doc.add_heading("2. Exploratory Data Analysis & Regression Plots", level=1)
    plot_files = sorted([f for f in os.listdir("outputs") if f.endswith(".png")])
    for fname in plot_files:
        title = fname.replace(".png", "").replace("_", " ").title()
        doc.add_heading(title, level=2)
        doc.add_picture(os.path.join("outputs", fname), width=Inches(6.0))

    report_path = "Logistics_Performance_Report.docx"
    doc.save(report_path)
    print(f"Report generated successfully -> {report_path}")

if __name__ == "__main__":
    build_report()