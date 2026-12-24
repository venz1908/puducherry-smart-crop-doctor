import json
import streamlit as st

@st.cache_resource(show_spinner=False)
def _load_model(model_path):
    import tensorflow as tf
    return tf.keras.models.load_model(model_path)

def load_detector(model_path, class_names_path):
    try:
        model = _load_model(str(model_path))
        with open(class_names_path, "r", encoding="utf-8") as f:
            class_names = json.load(f)
        return model, class_names, None
    except Exception as exc:
        return None, None, str(exc)

def predict(model, class_names, image_tensor):
    import numpy as np
    probabilities = model.predict(image_tensor, verbose=0)[0]
    index = int(np.argmax(probabilities))
    return {
        "class_name": class_names[index],
        "confidence": float(probabilities[index]),
        "probabilities": probabilities.tolist()
    }
