import streamlit as st
from pathlib import Path
from PIL import Image

from src.config import APP_NAME, DATA_PATH, MODEL_PATH, CLASS_NAMES_PATH
from src.translations import t
from src.data_manager import load_agriculture_data, get_dataset_summary, get_region_context, audit_crop_disease_mismatches
from src.image_processor import prepare_image, estimate_severity, make_overlay
from src.disease_detector import load_detector, predict
from src.recommendation_engine import get_recommendation
from src.visualizations import crop_distribution_chart, region_chart

st.set_page_config(page_title=APP_NAME, page_icon="🌱", layout="wide")

def apply_css():
    css = Path("assets/style.css")
    if css.exists():
        st.markdown(f"<style>{css.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

apply_css()

if "language" not in st.session_state:
    st.session_state.language = "en"

with st.sidebar:
    st.image("https://images.unsplash.com/photo-1500382017468-9049fed747ef?w=900", use_container_width=True)
    st.title("🌱 Smart Crop Doctor")
    st.session_state.language = st.selectbox(
        "Language / மொழி", ["en", "ta"],
        format_func=lambda x: "English" if x == "en" else "தமிழ்",
        index=0 if st.session_state.language == "en" else 1
    )
    lang = st.session_state.language
    st.caption(t("tagline", lang))
    page = st.radio(
        t("navigation", lang),
        [t("home", lang), t("scan", lang), t("data", lang), t("about", lang)]
    )

lang = st.session_state.language
data = load_agriculture_data(DATA_PATH)

def header(title_key, subtitle_key):
    st.title(t(title_key, lang))
    st.caption(t(subtitle_key, lang))
    st.divider()

if page == t("home", lang):
    header("home_title", "home_subtitle")
    summary = get_dataset_summary(data)
    cols = st.columns(4)
    metrics = [
        (t("records", lang), summary["records"]),
        (t("crops", lang), summary["crops"]),
        (t("regions", lang), summary["regions"]),
        (t("disease_types", lang), summary["pathogen_types"]),
    ]
    for col, (label, value) in zip(cols, metrics):
        col.metric(label, value)

    st.subheader(t("overview", lang))
    left, right = st.columns(2)
    with left:
        st.plotly_chart(crop_distribution_chart(data, lang), use_container_width=True)
    with right:
        st.plotly_chart(region_chart(data, lang), use_container_width=True)

    st.info(t("home_notice", lang))
    st.subheader(t("how_it_works", lang))
    steps = st.columns(4)
    for col, num, title in zip(steps, ["1", "2", "3", "4"],
                               [t("step1", lang), t("step2", lang), t("step3", lang), t("step4", lang)]):
        col.markdown(f"### {num}")
        col.write(title)

elif page == t("scan", lang):
    header("scan_title", "scan_subtitle")
    crops = {
        "Rice": "நெல்", "Pulses (Black Gram / Green Gram)": "பயறு",
        "Tomato": "தக்காளி", "Banana": "வாழை", "Chilli": "மிளகாய்"
    }
    crop_names = list(crops.keys())
    crop = st.selectbox(
        t("select_crop", lang), crop_names,
        format_func=lambda x: f"{x} / {crops[x]}" if lang == "ta" else x
    )
    region_names = sorted(data["Region"].dropna().unique().tolist()) if not data.empty else [
        "Bahour", "Villianur", "Oulgaret", "Karaikal", "Puducherry Urban"
    ]
    region = st.selectbox(t("select_region", lang), region_names)
    uploaded = st.file_uploader(t("upload_image", lang), type=["jpg", "jpeg", "png"])

    if uploaded:
        image = Image.open(uploaded).convert("RGB")
        st.image(image, caption=t("uploaded_image", lang), width=420)
        if st.button(t("analyze", lang), type="primary", use_container_width=True):
            model, class_names, model_error = load_detector(MODEL_PATH, CLASS_NAMES_PATH)
            if model is None:
                st.warning(t("model_missing", lang))
                st.code("python training/train_model.py --data_dir data/images", language="bash")
                st.caption(t("no_fake_prediction", lang))
            else:
                with st.spinner(t("analyzing", lang)):
                    tensor = prepare_image(image)
                    result = predict(model, class_names, tensor)
                    severity = estimate_severity(image)
                    overlay = make_overlay(image, severity["mask"])
                st.subheader(t("result", lang))
                a, b, c = st.columns(3)
                a.metric(t("predicted_class", lang), result["class_name"])
                b.metric(t("confidence", lang), f'{result["confidence"]:.1%}')
                c.metric(t("severity", lang), t(severity["level"].lower(), lang))
                col1, col2 = st.columns(2)
                with col1:
                    st.image(overlay, caption=t("affected_area_visual", lang), use_container_width=True)
                with col2:
                    st.metric(t("estimated_affected_area", lang), f'{severity["affected_percent"]:.1f}%')
                    st.caption(t("severity_caveat", lang))
                    rec = get_recommendation(crop, result["class_name"], lang)
                    st.markdown(f"**{t('recommended_action', lang)}**")
                    st.write(rec["advice"])
                    st.caption(rec["safety"])
                if result["confidence"] < 0.60:
                    st.warning(t("low_confidence", lang))
                st.info(t("expert_notice", lang))

elif page == t("data", lang):
    header("data_title", "data_subtitle")
    if data.empty:
        st.error(t("data_unavailable", lang))
    else:
        crop_filter = st.multiselect(t("filter_crop", lang), sorted(data["Crop_Name"].unique()))
        region_filter = st.multiselect(t("filter_region", lang), sorted(data["Region"].unique()))
        view = data.copy()
        if crop_filter:
            view = view[view["Crop_Name"].isin(crop_filter)]
        if region_filter:
            view = view[view["Region"].isin(region_filter)]
        st.dataframe(view, use_container_width=True, hide_index=True)
        st.download_button(t("download_filtered", lang), view.to_csv(index=False).encode("utf-8-sig"),
                           "filtered_agriculture_data.csv", "text/csv")
        audited = audit_crop_disease_mismatches(data)
        if not audited.empty:
            suspicious = audited[~audited["Crop_Disease_Plausible_By_Project_Rules"]]
            st.subheader("Dataset quality check / தரவு தரச் சரிபார்ப்பு")
            st.metric("Rows flagged for review", len(suspicious))
            if not suspicious.empty:
                st.dataframe(suspicious[["Record_ID", "Crop_Name", "Pest_Or_Disease", "Region"]],
                             use_container_width=True, hide_index=True)
            st.caption("Flags are rule-based review prompts, not definitive agronomic judgments.")

        st.subheader(t("region_context", lang))
        selected_region = st.selectbox(t("choose_region", lang), sorted(data["Region"].unique()))
        context = get_region_context(data, selected_region)
        st.write(f'{t("records_for_region", lang)}: {context["records"]}')
        st.write(f'{t("avg_temp", lang)}: {context["temperature"]:.1f} °C')
        st.write(f'{t("avg_humidity", lang)}: {context["humidity"]:.1f}%')
        st.caption(t("csv_caveat", lang))

else:
    header("about_title", "about_subtitle")
    st.markdown(t("about_text", lang))
    st.subheader(t("pipeline", lang))
    st.code("Farmer image → preprocessing → MobileNetV2 classifier\n"
            "             → HSV severity estimate\n"
            "             → crop-specific recommendation\n"
            "             → bilingual result", language="text")
    st.warning(t("prototype_warning", lang))

st.divider()
st.caption("Puducherry Smart Crop Doctor · AI agriculture decision-support prototype")
