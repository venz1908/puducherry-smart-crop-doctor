import pandas as pd

REQUIRED_COLUMNS = [
    "Record_ID", "Crop_Name", "Region", "Average_Temperature_C",
    "Humidity_Percent", "Pest_Or_Disease", "Pathogen_Type",
    "Severity_Level", "Recommended_Remedy", "Model_Confidence"
]

def load_agriculture_data(path):
    try:
        df = pd.read_csv(path)
        missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"CSV is missing required columns: {missing}")
        return df
    except FileNotFoundError:
        return pd.DataFrame(columns=REQUIRED_COLUMNS)

def get_dataset_summary(df):
    if df.empty:
        return {"records": 0, "crops": 0, "regions": 0, "pathogen_types": 0}
    return {
        "records": int(len(df)),
        "crops": int(df["Crop_Name"].nunique()),
        "regions": int(df["Region"].nunique()),
        "pathogen_types": int(df["Pathogen_Type"].nunique())
    }

def get_region_context(df, region):
    subset = df[df["Region"] == region]
    if subset.empty:
        return {"records": 0, "temperature": 0.0, "humidity": 0.0}
    return {
        "records": int(len(subset)),
        "temperature": float(subset["Average_Temperature_C"].mean()),
        "humidity": float(subset["Humidity_Percent"].mean())
    }

def audit_crop_disease_mismatches(df):
    """Exploratory audit; intentionally conservative and not a disease diagnosis."""
    known = {
        "Rice": ["Rice Blast", "Bacterial Leaf Blight"],
        "Tomato": ["Early Blight"],
        "Chilli": ["Early Blight", "Stem Borer", "Fruit Borer"],
        "Banana": ["Bacterial Leaf Blight"],
        "Pulses (Black Gram / Green Gram)": ["Yellow Mosaic Virus", "Stem Borer", "Fruit Borer"]
    }
    if df.empty:
        return pd.DataFrame()
    def plausible(row):
        crop = row["Crop_Name"]
        disease = str(row["Pest_Or_Disease"])
        allowed = known.get(crop, [])
        return any(term.lower() in disease.lower() for term in allowed)
    out = df.copy()
    out["Crop_Disease_Plausible_By_Project_Rules"] = out.apply(plausible, axis=1)
    return out
