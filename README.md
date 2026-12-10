# E-Commerce Delivery & Logistics Performance Analytics

End-to-end Python data analytics, statistical regression, and interactive Streamlit dashboard pipeline evaluating regional hub transit delays and SLA compliance. Built as a Data Analytics and Visualisation course(college) graded project.

## Project Structure
- `generate_data.py` — Generates synthetic e-commerce shipment records (`data/logistics_data.csv`).
- `analysis.py` — Runs exploratory data analysis, trains a Multiple Linear Regression transit-time predictor, and exports 12 diagnostic plots to `outputs/`.
- `app.py` — Interactive Streamlit dashboard with regional/monthly filters, KPIs, and live delivery-time estimation.
- `make_report.py` — Compiles hub metrics and all 12 visualizations into `Logistics_Performance_Report.docx`.

## Setup & Execution
```bash
pip install -r requirements.txt
python generate_data.py
python analysis.py
python make_report.py
python -m streamlit run app.py
