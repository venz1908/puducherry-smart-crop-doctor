# These are conservative project-report-aligned guidance notes, not prescriptions.
# Always verify diagnosis and current locally approved product labels with an extension officer.

ADVICE = {
    "Rice": {
        "rice blast": "Improve field monitoring and water management. The project report lists tricyclazole as a reference option; use any chemical only if currently approved and label-directed.",
        "bacterial": "Use clean planting material, field sanitation and locally recommended disease-management practices. Seek extension confirmation."
    },
    "Pulses (Black Gram / Green Gram)": {
        "yellow mosaic": "Remove and manage affected plants as advised by an extension officer; monitor whitefly vectors and consider non-chemical controls such as suitable sticky traps.",
        "pod borer": "Monitor flowering and pod formation, use integrated pest management and seek local advice on biological controls."
    },
    "Tomato": {
        "early blight": "Remove affected lower leaves where appropriate, avoid prolonged leaf wetness and improve spacing and sanitation.",
        "leaf curl": "Check for whitefly vectors, remove severely affected plants as locally advised and use clean seedlings."
    },
    "Banana": {
        "sigatoka": "Remove heavily affected leaves where appropriate, maintain field sanitation and seek locally approved disease-management guidance.",
        "bacterial": "Sanitize tools, avoid moving contaminated planting material and consult an extension officer."
    },
    "Chilli": {
        "fruit borer": "Monitor with pheromone traps and inspect fruits regularly. Consider integrated pest-management measures recommended locally.",
        "leaf curl": "Monitor whitefly vectors, use healthy seedlings and remove severely affected plants as advised."
    }
}

def get_recommendation(crop, predicted_class, lang="en"):
    label = str(predicted_class).lower()
    crop_advice = ADVICE.get(crop, {})
    advice = next((v for k, v in crop_advice.items() if k in label), None)
    if advice is None:
        advice = ("No crop-specific recommendation is configured for this predicted class. "
                  "Please confirm the diagnosis with a local agricultural extension officer.")
    if lang == "ta":
        # Keep technical diagnosis safe: show verified English guidance rather than inventing translations.
        safety = "பூச்சிக்கொல்லி அல்லது வேதிப்பொருள் பயன்படுத்துவதற்கு முன் உள்ளூர் வேளாண் விரிவாக்க அலுவலரிடம் உறுதிப்படுத்தவும்."
        return {"advice": advice, "safety": safety}
    return {
        "advice": advice,
        "safety": "Confirm the diagnosis and current product label with a local agricultural extension officer before any chemical use."
    }
