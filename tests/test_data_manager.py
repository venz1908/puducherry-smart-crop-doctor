import pandas as pd
from src.data_manager import get_dataset_summary, get_region_context, audit_crop_disease_mismatches

def sample():
    return pd.DataFrame([{
        "Record_ID": "REC_1", "Crop_Name": "Rice", "Region": "Bahour",
        "Average_Temperature_C": 30.0, "Humidity_Percent": 80.0,
        "Pest_Or_Disease": "Rice Blast", "Pathogen_Type": "Fungal",
        "Severity_Level": "Moderate", "Recommended_Remedy": "Test",
        "Model_Confidence": 0.9
    }])

def test_summary():
    result = get_dataset_summary(sample())
    assert result["records"] == 1
    assert result["crops"] == 1

def test_region_context():
    result = get_region_context(sample(), "Bahour")
    assert result["records"] == 1
    assert result["temperature"] == 30.0

def test_audit():
    result = audit_crop_disease_mismatches(sample())
    assert bool(result.iloc[0]["Crop_Disease_Plausible_By_Project_Rules"])
