import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# Load both models once (at startup, not per-request)
escorts_model = load_model("models/escorts_verifier2.h5")
brand_model = load_model("models/tractor_brand_classifier2.h5")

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
    img_array = preprocess_image(img_path)
    pred = escorts_model.predict(img_array, verbose=0)[0][0]
    # class_indices: escorts=0, not_escorts=1 → sigmoid closer to 0 = escorts
    is_escorts = pred < ESCORTS_THRESHOLD
    confidence = (1 - pred) if is_escorts else pred
    return is_escorts, float(confidence)

def classify_brand(img_path):
    """Returns (brand_series: str, confidence: float)"""
    img_array = preprocess_image(img_path)
    pred = brand_model.predict(img_array, verbose=0)[0]
    class_idx = np.argmax(pred)
    confidence = float(pred[class_idx])
    brand_series = BRAND_CLASSES[class_idx]
    return brand_series, confidence
 # new

combined_model = load_model("models/tractor_combined_classifier_finetuned.h5")

COMBINED_CLASSES = [
    "farmtrac_atom", "farmtrac_champion", "farmtrac_prorchard",
    "kubota_l", "kubota_mu", "kubota_neostar",
    "not_escorts",
    "powertrac_g", "powertrac_shaurya", "powertrac_steeltrac",
]

def classify_product(img_path):
    """Single call — returns (is_escorts, brand_or_none, confidence)"""
    img_array = preprocess_image(img_path)
    pred = combined_model.predict(img_array, verbose=0)[0]
    class_idx = np.argmax(pred)
    confidence = float(pred[class_idx])
    predicted_class = COMBINED_CLASSES[class_idx]

    is_escorts = predicted_class != "not_escorts"
    brand = predicted_class if is_escorts else None
    return is_escorts, brand, confidence
