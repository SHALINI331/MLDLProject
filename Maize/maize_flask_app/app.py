"""
=====================================================================
SMART MAIZE GROWTH STAGE PREDICTION SYSTEM  -  FLASK WEB EDITION
=====================================================================
A Flask web application that fuses two machine learning models to
assess maize crop growth stage and health:

    1. Random Forest model (sensor-based)   -> models/rf_model.pkl
    2. NASNet CNN model    (image-based)     -> models/nas_model.h5

The app compares both predictions. If they agree, the crop is
reported healthy. If they disagree, stage-specific agronomic and
fertilizer recommendations are generated from the image-based
prediction.

This is a web port of the original Tkinter desktop application -
same model logic and recommendation tables, served as a REST-style
JSON API consumed by an AJAX front end (templates/index.html).

Python : 3.10+
=====================================================================
"""

import os
import uuid
from datetime import datetime

import numpy as np
import pandas as pd
import joblib

from flask import Flask, render_template, request, jsonify, url_for

# TensorFlow / Keras is only needed for the CNN model. Imported
# defensively so the server still starts (with CNN disabled) if it
# isn't installed.
try:
    from tensorflow.keras.models import load_model
    from tensorflow.keras.preprocessing import image as keras_image
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False


# =====================================================================
# CONFIGURATION
# =====================================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
UPLOAD_DIR = os.path.join(BASE_DIR, "static", "uploads")

RF_MODEL_PATH = os.path.join(MODELS_DIR, "rf_model.pkl")
SCALER_PATH = os.path.join(MODELS_DIR, "scaler.pkl")
LABEL_ENCODER_PATH = os.path.join(MODELS_DIR, "label_encoder.pkl")
CNN_MODEL_PATH = os.path.join(MODELS_DIR, "nas_model.h5")

ALLOWED_IMAGE_EXTENSIONS = {"jpg", "jpeg", "png"}

CNN_CLASS_NAMES = [
    "Germination",
    "Grain Filling",
    "Harvesting",
    "Maturity",
    "Seedling",
    "Silking",
    "Tasseling",
    "Vegetative",
]

SENSOR_FEATURE_ORDER = [
    "Days_After_Sowing",
    "Temperature",
    "Humidity",
    "Soil_Moisture",
    "Rainfall",
    "NDVI",
]

CNN_INPUT_SIZE = (224, 224)

MAX_HISTORY_ENTRIES = 50


STAGE_SUGGESTIONS = {
    "Germination": [
        "Maintain adequate soil moisture.",
        "Use quality, disease-free seeds.",
        "Avoid water logging in the field.",
    ],
    "Seedling": [
        "Maintain proper irrigation.",
        "Protect seedlings from insects.",
        "Apply starter fertilizer.",
    ],
    "Vegetative": [
        "Apply Nitrogen fertilizer.",
        "Remove weeds.",
        "Monitor leaf color.",
    ],
    "Tasseling": [
        "Avoid water stress.",
        "Supply balanced nutrients.",
        "Check for pest attack.",
    ],
    "Silking": [
        "Maintain irrigation.",
        "Ensure pollination.",
        "Avoid drought.",
    ],
    "Grain Filling": [
        "Apply Potassium fertilizer.",
        "Continue irrigation.",
        "Monitor kernel development.",
    ],
    "Maturity": [
        "Reduce irrigation.",
        "Prepare for harvesting.",
    ],
    "Harvesting": [
        "Harvest the crop.",
        "Store grains properly.",
    ],
}

STAGE_FERTILIZER_RECOMMENDATIONS = {
    "Germination": "Apply basal dose of DAP (Di-Ammonium Phosphate) at sowing. Avoid excess Nitrogen at this stage.",
    "Seedling": "Apply starter fertilizer NPK 19:19:19 or a light Urea top-dressing to support early growth.",
    "Vegetative": "Apply split doses of Urea (Nitrogen) to boost vegetative growth and leaf development.",
    "Tasseling": "Apply balanced NPK with extra Potassium (MOP - Muriate of Potash) to support tassel development.",
    "Silking": "Apply Zinc Sulphate as a micronutrient and maintain Nitrogen levels to aid pollination.",
    "Grain Filling": "Apply Potassium (MOP) to improve kernel development. Reduce further Nitrogen application.",
    "Maturity": "Stop fertilizer application. Focus on reducing irrigation ahead of harvest.",
    "Harvesting": "No fertilizer needed at this stage. Ensure proper grain drying and storage.",
}

# ---------------------------------------------------------------------
# TAMIL (தமிழ்) TRANSLATIONS
# Every table above has a matching Tamil version below, keyed the same
# way, so English and Tamil guidance can be shown side by side.
# ---------------------------------------------------------------------

STAGE_NAMES_TA = {
    "Germination": "முளைப்பு நிலை",
    "Seedling": "நாற்று நிலை",
    "Vegetative": "இலை வளர்ச்சி நிலை",
    "Tasseling": "பூங்கொத்து நிலை",
    "Silking": "பட்டு நூல் நிலை",
    "Grain Filling": "தானிய நிரப்பு நிலை",
    "Maturity": "முதிர்ச்சி நிலை",
    "Harvesting": "அறுவடை நிலை",
}

STAGE_SUGGESTIONS_TA = {
    "Germination": [
        "போதுமான மண் ஈரப்பதத்தை பராமரிக்கவும்.",
        "தரமான, நோய் இல்லாத விதைகளைப் பயன்படுத்தவும்.",
        "வயலில் நீர் தேங்குவதைத் தவிர்க்கவும்.",
    ],
    "Seedling": [
        "சரியான நீர்ப்பாசனத்தை பராமரிக்கவும்.",
        "நாற்றுகளை பூச்சிகளிடமிருந்து பாதுகாக்கவும்.",
        "தொடக்க உரம் இடவும்.",
    ],
    "Vegetative": [
        "நைட்ரஜன் உரம் இடவும்.",
        "களைகளை அகற்றவும்.",
        "இலையின் நிறத்தை கண்காணிக்கவும்.",
    ],
    "Tasseling": [
        "நீர் பற்றாக்குறையைத் தவிர்க்கவும்.",
        "சமச்சீர் ஊட்டச்சத்துக்களை வழங்கவும்.",
        "பூச்சி தாக்குதலை சரிபார்க்கவும்.",
    ],
    "Silking": [
        "நீர்ப்பாசனத்தை பராமரிக்கவும்.",
        "மகரந்தச் சேர்க்கையை உறுதி செய்யவும்.",
        "வறட்சியைத் தவிர்க்கவும்.",
    ],
    "Grain Filling": [
        "பொட்டாசியம் உரம் இடவும்.",
        "நீர்ப்பாசனத்தைத் தொடரவும்.",
        "தானிய வளர்ச்சியை கண்காணிக்கவும்.",
    ],
    "Maturity": [
        "நீர்ப்பாசனத்தைக் குறைக்கவும்.",
        "அறுவடைக்கு தயார் செய்யவும்.",
    ],
    "Harvesting": [
        "பயிரை அறுவடை செய்யவும்.",
        "தானியங்களை சரியாக சேமிக்கவும்.",
    ],
}

STAGE_FERTILIZER_RECOMMENDATIONS_TA = {
    "Germination": "விதைப்பின் போது DAP (டை-அம்மோனியம் பாஸ்பேட்) அடிப்படை உரமாக இடவும். இந்த நிலையில் அதிக நைட்ரஜனைத் தவிர்க்கவும்.",
    "Seedling": "ஆரம்ப வளர்ச்சிக்கு உதவ NPK 19:19:19 தொடக்க உரம் அல்லது இலேசான யூரியா மேல்உரம் இடவும்.",
    "Vegetative": "இலை வளர்ச்சியை அதிகரிக்க யூரியா (நைட்ரஜன்) உரத்தை பிரிவுகளாக இடவும்.",
    "Tasseling": "பூங்கொத்து வளர்ச்சிக்கு உதவ கூடுதல் பொட்டாசியத்துடன் (MOP) சமச்சீர் NPK உரம் இடவும்.",
    "Silking": "மகரந்தச் சேர்க்கைக்கு உதவ ஜிங்க் சல்பேட் நுண்ணூட்டச்சத்தை இடவும், நைட்ரஜன் அளவை பராமரிக்கவும்.",
    "Grain Filling": "தானிய வளர்ச்சியை மேம்படுத்த பொட்டாசியம் (MOP) இடவும். மேலும் நைட்ரஜன் இடுவதை குறைக்கவும்.",
    "Maturity": "உரம் இடுவதை நிறுத்தவும். அறுவடைக்கு முன் நீர்ப்பாசனத்தைக் குறைப்பதில் கவனம் செலுத்தவும்.",
    "Harvesting": "இந்த நிலையில் உரம் தேவையில்லை. தானியங்களை சரியாக உலர்த்தி சேமிக்கவும்.",
}

MATCH_RECOMMENDATIONS_EN = [
    "Continue current irrigation schedule.",
    "Continue fertilizer application.",
    "Maintain soil moisture.",
    "Crop growth is healthy.",
]

MATCH_RECOMMENDATIONS_TA = [
    "தற்போதைய நீர்ப்பாசன அட்டவணையைத் தொடரவும்.",
    "உரமிடுவதைத் தொடரவும்.",
    "மண் ஈரப்பதத்தை பராமரிக்கவும்.",
    "பயிர் வளர்ச்சி ஆரோக்கியமாக உள்ளது.",
]

STATUS_TEXT_TA = {
    "NORMAL MAIZE GROWTH": "இயல்பான சோள வளர்ச்சி",
    "NEED IMPROVEMENT": "மேம்பாடு தேவை",
}

# ---------------------------------------------------------------------
# GROWTH-STAGE TIMELINE (used to compare the sensor prediction and the
# image prediction against the crop's *actual* Days After Sowing).
#
# CNN_CLASS_NAMES above is fixed to the CNN's softmax output order and
# must not be reordered. This list instead reflects the true
# chronological order maize passes through, and is used purely for
# "how many stages apart / ahead / behind" comparisons.
# ---------------------------------------------------------------------
GROWTH_STAGE_ORDER = [
    "Germination",
    "Seedling",
    "Vegetative",
    "Tasseling",
    "Silking",
    "Grain Filling",
    "Maturity",
    "Harvesting",
]

# Approximate Days-After-Sowing window typically associated with each
# stage (general reference values — adjust for local variety/climate).
STAGE_DAY_RANGES = {
    "Germination": (1, 7),
    "Seedling": (8, 20),
    "Vegetative": (21, 45),
    "Tasseling": (46, 55),
    "Silking": (56, 65),
    "Grain Filling": (66, 90),
    "Maturity": (91, 110),
    "Harvesting": (111, 140),
}


def format_day_range(stage: str) -> str:
    rng = STAGE_DAY_RANGES.get(stage)
    return f"{rng[0]}-{rng[1]} days" if rng else "N/A"


def stage_for_day(day_value: float):
    """Return the stage whose typical Days-After-Sowing window contains
    the given day value, or None if it falls outside all windows."""
    for stage, (lo, hi) in STAGE_DAY_RANGES.items():
        if lo <= day_value <= hi:
            return stage
    return None


# Generic corrective guidance layered on top of the stage-specific
# fertilizer note when the image-observed stage lags behind or runs
# ahead of what the recorded Days After Sowing would normally predict.
DELAYED_GROWTH_ACTIONS = [
    "Increase available Nitrogen to help the crop catch up on vegetative development.",
    "Check irrigation frequency — mild water stress is a common cause of delayed staging.",
    "Verify soil temperature; cool soil can slow germination and early growth.",
    "Apply a foliar micronutrient spray (Zinc, Boron) to support recovery growth.",
    "Re-check soil NDVI and nutrient levels for signs of deficiency or compaction.",
]

ADVANCED_GROWTH_ACTIONS = [
    "Ensure nutrient supply keeps pace with the faster-than-expected development.",
    "Watch for early Potassium and Nitrogen depletion given the accelerated growth rate.",
    "Maintain consistent irrigation so the crop doesn't outrun available soil moisture.",
    "Re-verify sensor calibration if the gap is unusually large, to rule out a reading error.",
]

DELAYED_GROWTH_ACTIONS_TA = [
    "இலை வளர்ச்சியை மீட்டெடுக்க கிடைக்கும் நைட்ரஜன் அளவை அதிகரிக்கவும்.",
    "நீர்ப்பாசன அதிர்வெண்ணை சரிபார்க்கவும் — லேசான நீர் பற்றாக்குறை பொதுவாக வளர்ச்சி தாமதத்திற்கு காரணமாகும்.",
    "மண் வெப்பநிலையை சரிபார்க்கவும்; குளிர்ந்த மண் முளைப்பு மற்றும் ஆரம்ப வளர்ச்சியை மெதுவாக்கும்.",
    "மீட்பு வளர்ச்சிக்கு உதவ இலை வழி நுண்ணூட்டச்சத்து தெளிப்பு (ஜிங்க், போரான்) செய்யவும்.",
    "குறைபாடு அல்லது மண் இறுக்கத்தின் அறிகுறிகளுக்காக மண் NDVI மற்றும் ஊட்டச்சத்து அளவுகளை மீண்டும் சரிபார்க்கவும்.",
]

ADVANCED_GROWTH_ACTIONS_TA = [
    "எதிர்பார்த்ததை விட வேகமான வளர்ச்சிக்கு ஏற்ப ஊட்டச்சத்து வழங்கலை உறுதி செய்யவும்.",
    "வேகமான வளர்ச்சி வீதத்தால் ஆரம்பகால பொட்டாசியம் மற்றும் நைட்ரஜன் குறைவை கவனிக்கவும்.",
    "வேகமாக வளரும் பயிர் கிடைக்கும் மண் ஈரப்பதத்தை மீறாதவாறு நிலையான நீர்ப்பாசனத்தை பராமரிக்கவும்.",
    "இடைவெளி அசாதாரணமாக பெரியதாக இருந்தால், அளவீட்டுப் பிழையை நீக்க சென்சார் அளவுத்திருத்தத்தை மீண்டும் சரிபார்க்கவும்.",
]

DIRECTION_LABELS_EN = {
    "delayed": "GROWTH DELAYED",
    "advanced": "GROWTH AHEAD OF SCHEDULE",
    "on_track": "ON TRACK",
    "unknown": "UNKNOWN",
}

DIRECTION_LABELS_TA = {
    "delayed": "வளர்ச்சி தாமதம்",
    "advanced": "வளர்ச்சி அட்டவணைக்கு முந்தியது",
    "on_track": "சரியான பாதையில் உள்ளது",
    "unknown": "தெரியவில்லை",
}


def analyze_growth_timeline(days_after_sowing: float, sensor_prediction: str, image_prediction: str):
    """Compares the sensor-based and image-based stage predictions
    against the actual recorded Days After Sowing, and produces a
    bilingual (English + Tamil) narrative + corrective recommendations
    describing whether the crop is on track, delayed, or ahead of its
    expected growth schedule."""

    sensor_range = format_day_range(sensor_prediction)
    image_range = format_day_range(image_prediction)
    expected_stage = stage_for_day(days_after_sowing)

    sensor_name_ta = STAGE_NAMES_TA.get(sensor_prediction, sensor_prediction)
    image_name_ta = STAGE_NAMES_TA.get(image_prediction, image_prediction)

    sensor_idx = GROWTH_STAGE_ORDER.index(sensor_prediction) if sensor_prediction in GROWTH_STAGE_ORDER else None
    image_idx = GROWTH_STAGE_ORDER.index(image_prediction) if image_prediction in GROWTH_STAGE_ORDER else None

    if sensor_idx is None or image_idx is None:
        return {
            "narrative_en": (
                f"Sensor prediction '{sensor_prediction}' ({sensor_range}) and image prediction "
                f"'{image_prediction}' ({image_range}) do not match, but one of these stages is "
                "outside the standard timeline, so a stage-gap comparison could not be computed."
            ),
            "narrative_ta": (
                f"சென்சார் கணிப்பு '{sensor_name_ta}' ({sensor_range}) மற்றும் படக் கணிப்பு "
                f"'{image_name_ta}' ({image_range}) பொருந்தவில்லை, ஆனால் இந்த நிலைகளில் ஒன்று "
                "நிலையான காலவரிசைக்கு வெளியே உள்ளது, எனவே நிலை-இடைவெளி ஒப்பீட்டைக் கணக்கிட முடியவில்லை."
            ),
            "direction": "unknown",
            "direction_label_en": DIRECTION_LABELS_EN["unknown"],
            "direction_label_ta": DIRECTION_LABELS_TA["unknown"],
            "gap_stages": None,
            "actions_en": [],
            "actions_ta": [],
        }

    gap_stages = sensor_idx - image_idx  # positive => image lags behind sensor/schedule

    if gap_stages > 0:
        direction = "delayed"
        count = 3 + min(gap_stages, 2)
        actions_en = DELAYED_GROWTH_ACTIONS[:count]
        actions_ta = DELAYED_GROWTH_ACTIONS_TA[:count]
        plural_en = "s" if gap_stages != 1 else ""
        narrative_en = (
            f"At {days_after_sowing:g} Days After Sowing, sensor readings place the crop in the "
            f"'{sensor_prediction}' stage (typically {sensor_range}), but the uploaded image still shows "
            f"'{image_prediction}' stage characteristics (typically {image_range}). "
            f"This is {gap_stages} growth stage{plural_en} behind schedule, "
            "indicating the crop's visible development is lagging the expected timeline."
        )
        narrative_ta = (
            f"விதைத்த {days_after_sowing:g} நாட்களில், சென்சார் தரவுகளின்படி பயிர் '{sensor_name_ta}' "
            f"நிலையில் இருக்க வேண்டும் (பொதுவாக {sensor_range}), ஆனால் பதிவேற்றிய படத்தில் இன்னும் "
            f"'{image_name_ta}' நிலையின் அடையாளங்களே தெரிகின்றன (பொதுவாக {image_range}). "
            f"இது எதிர்பார்த்த காலவரிசையை விட {gap_stages} வளர்ச்சி நிலை(கள்) பின்தங்கியுள்ளது, "
            "பயிரின் காணக்கூடிய வளர்ச்சி தாமதமாகிறது என்பதைக் குறிக்கிறது."
        )
    elif gap_stages < 0:
        direction = "advanced"
        count = 2 + min(abs(gap_stages), 2)
        actions_en = ADVANCED_GROWTH_ACTIONS[:count]
        actions_ta = ADVANCED_GROWTH_ACTIONS_TA[:count]
        plural_en = "s" if abs(gap_stages) != 1 else ""
        narrative_en = (
            f"At {days_after_sowing:g} Days After Sowing, sensor readings place the crop in the "
            f"'{sensor_prediction}' stage (typically {sensor_range}), but the uploaded image already shows "
            f"'{image_prediction}' stage characteristics (typically {image_range}). "
            f"This is {abs(gap_stages)} growth stage{plural_en} ahead of schedule, "
            "indicating the crop is developing faster than the typical timeline for its age."
        )
        narrative_ta = (
            f"விதைத்த {days_after_sowing:g} நாட்களில், சென்சார் தரவுகளின்படி பயிர் '{sensor_name_ta}' "
            f"நிலையில் இருக்க வேண்டும் (பொதுவாக {sensor_range}), ஆனால் பதிவேற்றிய படத்தில் ஏற்கனவே "
            f"'{image_name_ta}' நிலையின் அடையாளங்கள் தெரிகின்றன (பொதுவாக {image_range}). "
            f"இது எதிர்பார்த்த காலவரிசையை விட {abs(gap_stages)} வளர்ச்சி நிலை(கள்) முந்தியுள்ளது, "
            "பயிர் அதன் வயதுக்கான வழக்கமான காலவரிசையை விட வேகமாக வளர்கிறது என்பதைக் குறிக்கிறது."
        )
    else:
        direction = "on_track"
        actions_en = []
        actions_ta = []
        narrative_en = (
            f"Sensor and image predictions map to the same growth-stage position on the timeline "
            f"even though the labels differ ('{sensor_prediction}' vs '{image_prediction}')."
        )
        narrative_ta = (
            f"பெயர்கள் வேறுபட்டாலும் ('{sensor_name_ta}' vs '{image_name_ta}'), சென்சார் மற்றும் படக் "
            "கணிப்புகள் காலவரிசையில் ஒரே வளர்ச்சி நிலைப் பகுதியையே குறிக்கின்றன."
        )

    if expected_stage and expected_stage != sensor_prediction:
        expected_name_ta = STAGE_NAMES_TA.get(expected_stage, expected_stage)
        narrative_en += (
            f" Note: {days_after_sowing:g} days after sowing typically corresponds to the "
            f"'{expected_stage}' stage ({format_day_range(expected_stage)})."
        )
        narrative_ta += (
            f" குறிப்பு: விதைத்த {days_after_sowing:g} நாட்கள் பொதுவாக '{expected_name_ta}' நிலையைக் "
            f"குறிக்கும் ({format_day_range(expected_stage)})."
        )

    return {
        "narrative_en": narrative_en,
        "narrative_ta": narrative_ta,
        "direction": direction,
        "direction_label_en": DIRECTION_LABELS_EN[direction],
        "direction_label_ta": DIRECTION_LABELS_TA[direction],
        "gap_stages": gap_stages,
        "actions_en": actions_en,
        "actions_ta": actions_ta,
    }


# =====================================================================
# APP SETUP
# =====================================================================

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB upload limit
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# In-memory prediction history (per server process). Resets on restart.
# For a multi-user production deployment, replace with a database.
prediction_history = []

# Model handles, populated by load_models().
rf_model = None
scaler = None
label_encoder = None
cnn_model = None
models_ready = False
missing_files = []


def load_models():
    """Load the RF model, scaler, label encoder, and CNN model.
    Missing files are handled gracefully: the server still starts, but
    /predict returns a clear error until the model files are placed
    inside the models/ folder."""
    global rf_model, scaler, label_encoder, cnn_model, models_ready, missing_files

    missing_files = []

    if os.path.exists(RF_MODEL_PATH):
        rf_model = joblib.load(RF_MODEL_PATH)
    else:
        missing_files.append("models/rf_model.pkl")

    if os.path.exists(SCALER_PATH):
        scaler = joblib.load(SCALER_PATH)
    else:
        missing_files.append("models/scaler.pkl")

    if os.path.exists(LABEL_ENCODER_PATH):
        label_encoder = joblib.load(LABEL_ENCODER_PATH)
    else:
        missing_files.append("models/label_encoder.pkl")

    if not TENSORFLOW_AVAILABLE:
        missing_files.append("tensorflow (pip install tensorflow)")
    elif os.path.exists(CNN_MODEL_PATH):
        cnn_model = load_model(CNN_MODEL_PATH)
    else:
        missing_files.append("models/nas_model.h5")

    models_ready = len(missing_files) == 0


load_models()


# =====================================================================
# HELPERS
# =====================================================================

def allowed_image(filename: str) -> bool:
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_IMAGE_EXTENSIONS
    )


def read_sensor_inputs(form) -> dict:
    """Read and validate sensor fields from the submitted form. Raises
    ValueError with a user-friendly message if any field is missing or
    invalid."""
    field_map = {
        "Days_After_Sowing": "days_after_sowing",
        "Temperature": "temperature",
        "Humidity": "humidity",
        "Soil_Moisture": "soil_moisture",
        "Rainfall": "rainfall",
        "NDVI": "ndvi",
    }

    values = {}
    for feature_name, form_key in field_map.items():
        raw_value = (form.get(form_key) or "").strip()
        if raw_value == "":
            raise ValueError(f"'{feature_name.replace('_', ' ')}' cannot be empty.")
        try:
            values[feature_name] = float(raw_value)
        except ValueError as exc:
            raise ValueError(f"'{feature_name.replace('_', ' ')}' must be a number.") from exc

    return values


def run_rf_prediction(sensor_values: dict):
    """Run the Random Forest sensor-based prediction. Returns
    (predicted stage label, {stage_name: probability_percent})."""
    df = pd.DataFrame([sensor_values])[SENSOR_FEATURE_ORDER]
    scaled = scaler.transform(df)
    pred = rf_model.predict(scaled)
    label = str(label_encoder.inverse_transform(pred)[0])

    probabilities = {}
    if hasattr(rf_model, "predict_proba"):
        proba = rf_model.predict_proba(scaled)[0]
        class_labels = label_encoder.inverse_transform(rf_model.classes_)
        probabilities = {
            str(stage): float(prob) * 100.0 for stage, prob in zip(class_labels, proba)
        }

    return label, probabilities


def run_cnn_prediction(image_path: str):
    """Run the NASNet CNN image-based prediction. Returns
    (predicted stage label, confidence percentage,
    {stage_name: probability_percent})."""
    img = keras_image.load_img(image_path, target_size=CNN_INPUT_SIZE)
    img_array = keras_image.img_to_array(img)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = cnn_model.predict(img_array, verbose=0)
    index = int(np.argmax(prediction))
    confidence = float(np.max(prediction)) * 100.0

    if index >= len(CNN_CLASS_NAMES):
        label = f"Class {index}"
    else:
        label = CNN_CLASS_NAMES[index]

    probabilities = {
        CNN_CLASS_NAMES[i]: float(prediction[0][i]) * 100.0
        for i in range(min(len(CNN_CLASS_NAMES), prediction.shape[1]))
    }

    return label, confidence, probabilities


# =====================================================================
# ROUTES
# =====================================================================

@app.route("/")
def index():
    return render_template(
        "index.html",
        models_ready=models_ready,
        missing_files=missing_files,
        stage_names=CNN_CLASS_NAMES,
    )


@app.route("/predict", methods=["POST"])
def predict():
    if not models_ready:
        return jsonify({
            "error": "Models are not loaded. Missing: " + ", ".join(missing_files)
        }), 503

    if "image" not in request.files or request.files["image"].filename == "":
        return jsonify({"error": "Please upload a maize image first."}), 400

    image_file = request.files["image"]
    if not allowed_image(image_file.filename):
        return jsonify({"error": "Image must be a .jpg, .jpeg, or .png file."}), 400

    try:
        sensor_values = read_sensor_inputs(request.form)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    # Save the uploaded image with a unique name so previews don't clash.
    ext = image_file.filename.rsplit(".", 1)[1].lower()
    saved_name = f"{uuid.uuid4().hex}.{ext}"
    saved_path = os.path.join(UPLOAD_DIR, saved_name)
    image_file.save(saved_path)

    try:
        sensor_prediction, rf_probabilities = run_rf_prediction(sensor_values)
        image_prediction, confidence, cnn_probabilities = run_cnn_prediction(saved_path)
    except Exception as exc:  # noqa: BLE001
        return jsonify({"error": f"Prediction failed: {exc}"}), 500

    is_match = sensor_prediction == image_prediction
    status_text = "NORMAL MAIZE GROWTH" if is_match else "NEED IMPROVEMENT"
    status_text_ta = STATUS_TEXT_TA[status_text]

    timeline = None
    if is_match:
        recommendations_en = list(MATCH_RECOMMENDATIONS_EN)
        recommendations_ta = list(MATCH_RECOMMENDATIONS_TA)
        fertilizer_note_en = STAGE_FERTILIZER_RECOMMENDATIONS.get(
            image_prediction, "No specific fertilizer guidance available for this stage."
        )
        fertilizer_note_ta = STAGE_FERTILIZER_RECOMMENDATIONS_TA.get(
            image_prediction, "இந்த நிலைக்கு குறிப்பிட்ட உர வழிகாட்டுதல் இல்லை."
        )
    else:
        # Compare both predictions against the actual Days After Sowing
        # to determine whether the crop is behind, ahead, or simply
        # mislabeled relative to its expected growth timeline.
        timeline = analyze_growth_timeline(
            sensor_values["Days_After_Sowing"], sensor_prediction, image_prediction
        )

        recommendations_en = list(STAGE_SUGGESTIONS.get(image_prediction, ["Monitor crop regularly."]))
        recommendations_ta = list(STAGE_SUGGESTIONS_TA.get(image_prediction, ["பயிரை தொடர்ந்து கண்காணிக்கவும்."]))
        recommendations_en += timeline["actions_en"]
        recommendations_ta += timeline["actions_ta"]

        base_fertilizer_en = STAGE_FERTILIZER_RECOMMENDATIONS.get(
            image_prediction, "No specific fertilizer guidance available for this stage."
        )
        base_fertilizer_ta = STAGE_FERTILIZER_RECOMMENDATIONS_TA.get(
            image_prediction, "இந்த நிலைக்கு குறிப்பிட்ட உர வழிகாட்டுதல் இல்லை."
        )
        if timeline["direction"] == "delayed":
            fertilizer_note_en = (
                f"{base_fertilizer_en} Since growth is lagging behind schedule, prioritize a quick-release "
                "Nitrogen top-dressing plus a micronutrient (Zinc/Boron) foliar spray to accelerate catch-up growth."
            )
            fertilizer_note_ta = (
                f"{base_fertilizer_ta} வளர்ச்சி அட்டவணையை விட பின்தங்கியுள்ளதால், விரைவாக செயல்படும் நைட்ரஜன் "
                "மேல்உரம் மற்றும் நுண்ணூட்டச்சத்து (ஜிங்க்/போரான்) இலை வழி தெளிப்பை முன்னுரிமையாக செய்து "
                "மீட்பு வளர்ச்சியை துரிதப்படுத்தவும்."
            )
        elif timeline["direction"] == "advanced":
            fertilizer_note_en = (
                f"{base_fertilizer_en} Since growth is ahead of schedule, keep nutrient and irrigation supply "
                "consistent so the faster-growing crop doesn't run short before the next stage."
            )
            fertilizer_note_ta = (
                f"{base_fertilizer_ta} வளர்ச்சி அட்டவணையை விட முந்தியுள்ளதால், அடுத்த நிலைக்கு முன் பயிர் "
                "பற்றாக்குறையை சந்திக்காதவாறு ஊட்டச்சத்து மற்றும் நீர்ப்பாசன வழங்கலை நிலையாக பராமரிக்கவும்."
            )
        else:
            fertilizer_note_en = base_fertilizer_en
            fertilizer_note_ta = base_fertilizer_ta

    timestamp = datetime.now().strftime("%H:%M:%S")

    entry = {
        "time": timestamp,
        "sensor_prediction": sensor_prediction,
        "image_prediction": image_prediction,
        "confidence": round(confidence, 2),
        "status": status_text,
        "status_ta": status_text_ta,
        "is_match": is_match,
    }
    prediction_history.insert(0, entry)
    del prediction_history[MAX_HISTORY_ENTRIES:]

    decision_en = (
        "Both predictions matched."
        if is_match
        else "Sensor prediction and image prediction do not match."
    )
    decision_ta = (
        "இரண்டு கணிப்புகளும் பொருந்தின."
        if is_match
        else "சென்சார் கணிப்பு மற்றும் படக் கணிப்பு பொருந்தவில்லை."
    )

    response = {
        "sensor_prediction": sensor_prediction,
        "sensor_prediction_ta": STAGE_NAMES_TA.get(sensor_prediction, sensor_prediction),
        "image_prediction": image_prediction,
        "image_prediction_ta": STAGE_NAMES_TA.get(image_prediction, image_prediction),
        "confidence": round(confidence, 2),
        "status": status_text,
        "status_ta": status_text_ta,
        "is_match": is_match,
        "decision": decision_en,
        "decision_ta": decision_ta,
        "recommendations_en": recommendations_en,
        "recommendations_ta": recommendations_ta,
        "fertilizer_note_en": fertilizer_note_en,
        "fertilizer_note_ta": fertilizer_note_ta,
        "timeline": timeline,
        "days_after_sowing": sensor_values["Days_After_Sowing"],
        "sensor_day_range": format_day_range(sensor_prediction),
        "image_day_range": format_day_range(image_prediction),
        "timestamp": timestamp,
        "image_url": url_for("static", filename=f"uploads/{saved_name}"),
        "rf_probabilities": rf_probabilities,
        "cnn_probabilities": cnn_probabilities,
        "stage_order": CNN_CLASS_NAMES,
        "history": prediction_history,
    }
    return jsonify(response)


@app.route("/reset-history", methods=["POST"])
def reset_history():
    prediction_history.clear()
    return jsonify({"ok": True})


@app.route("/status")
def status():
    return jsonify({"models_ready": models_ready, "missing_files": missing_files})


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
