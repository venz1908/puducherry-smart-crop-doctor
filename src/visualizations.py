import plotly.express as px

def crop_distribution_chart(df, lang="en"):
    counts = df["Crop_Name"].value_counts().rename_axis("Crop").reset_index(name="Records")
    return px.bar(counts, x="Crop", y="Records", title="Records by crop" if lang == "en" else "பயிர் வாரியான பதிவுகள்")

def region_chart(df, lang="en"):
    counts = df["Region"].value_counts().rename_axis("Region").reset_index(name="Records")
    return px.bar(counts, x="Region", y="Records", title="Records by region" if lang == "en" else "பகுதி வாரியான பதிவுகள்")
