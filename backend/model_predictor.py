import numpy as np
from pathlib import Path
from tensorflow.keras.layers import Dense
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class CompatibleDense(Dense):
    """Load H5 Dense configs written by Keras versions with extra metadata."""

    @classmethod
    def from_config(cls, config):
        config = dict(config)
        config.pop("quantization_config", None)
        return super().from_config(config)


def load_legacy_h5_model(path):
    # Older Keras releases reject quantization_config even when its value is
    # None. It does not affect inference for these unquantized checkpoints.
    model_path = Path(path)
    if not model_path.is_absolute():
        model_path = PROJECT_ROOT / model_path
    if not model_path.is_file():
        raise FileNotFoundError(f"Required model checkpoint not found: {model_path}")
    return load_model(str(model_path), compile=False, custom_objects={"Dense": CompatibleDense})

# These checkpoints are used only by the separate legacy CLI workflow. Keep
# them out of API startup: the active web API uses the combined classifier
# below, and old H5 files may not deserialize with newer Keras versions.
escorts_model = None
brand_model = None

BRAND_CLASSES = [
    "farmtrac_atom", "farmtrac_champion", "farmtrac_prorchard",
    "kubota_l", "kubota_mu", "kubota_neostar",
    "powertrac_g", "powertrac_shaurya", "powertrac_steeltrac"
]

IMG_SIZE = (224, 224)
ESCORTS_THRESHOLD = 0.5      # sigmoid output ke liye
BRAND_CONFIDENCE_THRESHOLD = 0.70   # 70%, MVP ke liye reasonable

def preprocess_image(img_path):
    img = image.load_img(img_path, target_size=IMG_SIZE)
    img_array = image.img_to_array(img) / 255.0
    return np.expand_dims(img_array, axis=0)

def check_escorts_product(img_path):
    """Returns (is_escorts: bool, confidence: float)"""
    global escorts_model
    if escorts_model is None:
        escorts_model = load_legacy_h5_model("models/escorts_verifier2.h5")
    img_array = preprocess_image(img_path)
    pred = escorts_model.predict(img_array, verbose=0)[0][0]
    # class_indices: escorts=0, not_escorts=1 → sigmoid closer to 0 = escorts
    is_escorts = pred < ESCORTS_THRESHOLD
    confidence = (1 - pred) if is_escorts else pred
    return is_escorts, float(confidence)

def classify_brand(img_path):
    """Returns (brand_series: str, confidence: float)"""
    global brand_model
    if brand_model is None:
        brand_model = load_legacy_h5_model("models/tractor_brand_classifier2.h5")
    img_array = preprocess_image(img_path)
    pred = brand_model.predict(img_array, verbose=0)[0]
    class_idx = np.argmax(pred)
    confidence = float(pred[class_idx])
    brand_series = BRAND_CLASSES[class_idx]
    return brand_series, confidence
 # new

combined_model = load_legacy_h5_model("models/tractor_combined_classifier_finetuned.h5")

COMBINED_CLASSES = [
    "farmtrac_atom", "farmtrac_champion", "farmtrac_prorchard",
    "kubota_l", "kubota_mu", "kubota_neostar",
    "not_escorts",
    "powertrac_g", "powertrac_shaurya", "powertrac_steeltrac",
]

def classify_product(img_path):
    """Single call — returns (is_escorts, brand_or_none, confidence)"""
    is_escorts, brand, confidence, _ = classify_product_detailed(img_path)
    return is_escorts, brand, confidence


def classify_product_detailed(img_path):
    """Return the product decision and the three highest class scores."""
    img_array = preprocess_image(img_path)
    pred = combined_model.predict(img_array, verbose=0)[0]
    if len(pred) != len(COMBINED_CLASSES):
        raise ValueError(
            f"Combined classifier returned {len(pred)} classes; "
            f"expected {len(COMBINED_CLASSES)}. Check COMBINED_CLASSES against the checkpoint."
        )
    class_idx = np.argmax(pred)
    confidence = float(pred[class_idx])
    predicted_class = COMBINED_CLASSES[class_idx]
    top_indices = np.argsort(pred)[-3:][::-1]
    top_predictions = [
        {"className": COMBINED_CLASSES[index], "confidence": float(pred[index])}
        for index in top_indices
    ]

    is_escorts = predicted_class != "not_escorts"
    brand = predicted_class if is_escorts else None
    return is_escorts, brand, confidence, top_predictions
