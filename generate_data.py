import os
import numpy as np
import pandas as pd

def generate_logistics_data(num_rows=10500, seed=42):
    np.random.seed(seed)

    hubs = ["Bengaluru", "Mumbai", "Delhi NCR", "Hyderabad", "Pune", "Chennai"]
    hub_base_delay = {
        "Bengaluru": 3.5,
        "Mumbai": 4.2,
        "Delhi NCR": 4.8,
        "Hyderabad": 2.9,
        "Pune": 2.6,
        "Chennai": 3.1,
    }

    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
              "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    # Monsoon (Jul-Aug) and Festive sale peaks (Oct-Nov) increase transit times
    month_multiplier = {
        "Jan": 1.00, "Feb": 0.98, "Mar": 1.02, "Apr": 1.05,
        "May": 1.08, "Jun": 1.15, "Jul": 1.28, "Aug": 1.25,
        "Sep": 1.10, "Oct": 1.35, "Nov": 1.32, "Dec": 1.12
    }

    chosen_hubs = np.random.choice(hubs, size=num_rows, p=[0.22, 0.20, 0.20, 0.14, 0.12, 0.12])
    chosen_months = np.random.choice(months, size=num_rows)

    # Continuous predictor features
    distance_km = np.round(np.random.gamma(shape=2.5, scale=180.0, size=num_rows) + 15.0, 2)
    package_weight_kg = np.round(np.random.exponential(scale=3.2, size=num_rows) + 0.3, 2)
    traffic_index = np.round(np.clip(np.random.normal(loc=55, scale=18, size=num_rows), 10, 100), 1)
    warehouse_dispatch_hrs = np.round(np.clip(np.random.gamma(shape=2.0, scale=2.2, size=num_rows), 0.5, 24.0), 2)
    weather_severity = np.round(np.clip(np.random.beta(a=2.0, b=5.0, size=num_rows) * 10, 0, 10), 2)

    # Correlated continuous target: Total Delivery Time (Hours)
    hub_offset = np.array([hub_base_delay[h] for h in chosen_hubs])
    season_factor = np.array([month_multiplier[m] for m in chosen_months])
    noise = np.random.normal(loc=0.0, scale=2.4, size=num_rows)

    raw_delivery_hrs = (
        hub_offset
        + 0.045 * distance_km
        + 0.42 * package_weight_kg
        + 0.11 * traffic_index
        + 0.95 * warehouse_dispatch_hrs
        + 0.85 * weather_severity
    ) * season_factor + noise

    delivery_time_hrs = np.round(np.clip(raw_delivery_hrs, 2.0, None), 2)

    # Categorical SLA Status bucket (mirrors AQI severity buckets)
    def classify_sla(hrs):
        if hrs <= 24.0:
            return "Early"
        elif hrs <= 42.0:
            return "On-Time"
        elif hrs <= 60.0:
            return "Delayed"
        else:
            return "Critical"

    sla_status = [classify_sla(h) for h in delivery_time_hrs]

    df = pd.DataFrame({
        "Shipment_ID": [f"SHP{100000 + i}" for i in range(num_rows)],
        "Hub_City": chosen_hubs,
        "Month": chosen_months,
        "Distance_km": distance_km,
        "Package_Weight_kg": package_weight_kg,
        "Traffic_Index": traffic_index,
        "Warehouse_Dispatch_hrs": warehouse_dispatch_hrs,
        "Weather_Severity": weather_severity,
        "Delivery_Time_Hrs": delivery_time_hrs,
        "SLA_Status": sla_status
    })

    os.makedirs("data", exist_ok=True)
    output_path = os.path.join("data", "logistics_data.csv")
    df.to_csv(output_path, index=False)
    print(f"Generated {len(df)} records -> {output_path} ({os.path.getsize(output_path) / 1024:.1f} KB)")

if __name__ == "__main__":
    generate_logistics_data()