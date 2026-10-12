from __future__ import annotations
import argparse
from difflib import SequenceMatcher
from functools import lru_cache
import re
import shutil
import tempfile
from pathlib import Path

try:
    from backend.train_product_cnn import DEFAULT_MODEL_PATH, predict_image
except ImportError:
    from train_product_cnn import DEFAULT_MODEL_PATH, predict_image


BACKEND_DIR = Path(__file__).resolve().parent
DEFAULT_SONY_KEYWORDS = BACKEND_DIR / "brand_rules" / "sony_keywords.txt"
DEFAULT_OTHER_BRAND_KEYWORDS = BACKEND_DIR / "brand_rules" / "other_brand_keywords.txt"
DEFAULT_UNKNOWN_THRESHOLD = 0.60
COMMON_TESSERACT_PATHS = (
    Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
    Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"),
)


class OcrUnavailableError(RuntimeError):
    """Raised when no OCR engine can run in the current environment."""


def import_easyocr():
    try:
        import easyocr
    except ImportError as exc:
        raise OcrUnavailableError(
            "EasyOCR is required for OCR checking.\n"
            "Install it with: python -m pip install easyocr opencv-python"
        ) from exc
    except OSError as exc:
        raise OcrUnavailableError(
            "EasyOCR/PyTorch could not start on this machine right now.\n"
            "Close heavy apps or restart the terminal, then try again.\n"
            f"Original error: {exc}"
        ) from exc
    return easyocr


@lru_cache(maxsize=1)
def get_easyocr_reader():
    easyocr = import_easyocr()
    try:
        return easyocr.Reader(["en"], gpu=False)
    except (RuntimeError, OSError) as exc:
        raise OcrUnavailableError(
            "EasyOCR/PyTorch could not start on this machine right now.\n"
            "Close heavy apps or restart the terminal, then try again.\n"
            f"Original error: {exc}"
        ) from exc


def normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def clean_ocr_text(text: str) -> str:
    """Clean OCR output by removing noise and formatting text for display."""
    if not text.strip():
        return text
    
    # Remove common OCR artifacts and noise patterns
    text = re.sub(r"[^\w\s\-/\.|()&]", "", text)  # Keep only useful chars
    text = re.sub(r"\s{2,}", " ", text)  # Remove excess spaces
    text = re.sub(r"([a-z])\s+([a-z])", r"\1\2", text)  # Remove spaces in mid-word
    
    return text.strip()


def load_keywords(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"Keyword file not found: {path}")
    return [
        normalize_text(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]


def find_keyword_matches(text: str, keywords: list[str]) -> list[str]:
    normalized = normalize_text(text)
    normalized_text = f" {normalized} "
    text_tokens = normalized.split()
    matches = []
    for keyword in keywords:
        normalized_keyword = normalize_text(keyword)
        if f" {normalized_keyword} " in normalized_text:
            matches.append(keyword)
            continue

        if (
            " " not in normalized_keyword
            and 4 <= len(normalized_keyword) <= 8
            and any(
                len(token) >= 3
                and abs(len(token) - len(normalized_keyword)) <= 1
                and SequenceMatcher(None, token, normalized_keyword).ratio() >= 0.75
                for token in text_tokens
            )
        ):
            matches.append(keyword)
    return matches


def easyocr_result_text(result) -> str:
    if isinstance(result, str):
        return result.strip()
    if isinstance(result, (list, tuple)):
        for item in result:
            if isinstance(item, str):
                return item.strip()
    return ""


def unique_text_lines(results) -> list[str]:
    lines = []
    seen = set()
    for result in results:
        text = easyocr_result_text(result)
        normalized = normalize_text(text)
        if text and normalized not in seen:
            lines.append(text)
            seen.add(normalized)
    return lines


def read_text_from_image(image_path: Path) -> str:
    candidates = build_ocr_candidates(image_path)
    tesseract_text = read_text_with_tesseract(candidates)
    if tesseract_text:
        return tesseract_text

    try:
        reader = get_easyocr_reader()
        results = []
        for candidate_path in candidates:
            try:
                candidate_results = reader.readtext(
                    str(candidate_path),
                    detail=1,
                    paragraph=True,
                    canvas_size=900,
                    mag_ratio=1.0,
                )
            except (RuntimeError, OSError) as exc:
                print(f"OCR skipped {candidate_path.name}: {exc}")
                continue
            results.extend(candidate_results)
        return " ".join(unique_text_lines(results))
    except OcrUnavailableError as easyocr_error:
        first_line = str(easyocr_error).splitlines()[0]
        print(f"{first_line} Continuing without OCR text.")
        print("Tesseract OCR fallback is not available or did not detect text.")
        return ""


def read_text_with_tesseract(candidate_paths: list[Path], min_confidence: int = 75) -> str:
    try:
        import pytesseract
        from pytesseract import Output
    except ImportError:
        return ""

    tesseract_command = find_tesseract_command()
    if not tesseract_command:
        return ""
    pytesseract.pytesseract.tesseract_cmd = tesseract_command

    best_result = ""
    for candidate_path in candidate_paths:
        try:
            data = pytesseract.image_to_data(
                str(candidate_path),
                lang="eng",
                config="--psm 6",
                output_type=Output.DICT,
            )
        except (OSError, RuntimeError, pytesseract.TesseractError):
            continue

        confident_words = []
        for word, conf in zip(data.get("text", []), data.get("conf", [])):
            word = word.strip()
            if not word:
                continue
            try:
                conf_value = float(conf)
            except (TypeError, ValueError):
                continue
            if conf_value >= min_confidence:
                confident_words.append(word)

        candidate_text = " ".join(confident_words).strip()
        if len(candidate_text) > len(best_result):
            best_result = candidate_text

    return best_result


def find_tesseract_command() -> str | None:
    command = shutil.which("tesseract")
    if command:
        return command
    for path in COMMON_TESSERACT_PATHS:
        if path.exists():
            return str(path)
    return None


def build_ocr_candidates(image_path: Path) -> list[Path]:
    try:
        import cv2
    except ImportError:
        return [image_path]

    image = cv2.imread(str(image_path))
    if image is None:
        return [image_path]

    temp_dir = Path(tempfile.mkdtemp(prefix="product_ocr_"))
    height, width = image.shape[:2]
    max_side = max(height, width)

    candidates = [image_path]
    working_image = image
    if max_side > 1800:
        scale = 1800 / max_side
        working_image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        save_path = temp_dir / "resized.jpg"
        cv2.imwrite(str(save_path), working_image)
        candidates = [save_path]
    elif max_side < 1000:
        scale = 1000 / max_side
        working_image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        save_path = temp_dir / "upscaled.jpg"
        cv2.imwrite(str(save_path), working_image)
        candidates.append(save_path)

    def save_candidate(name: str, candidate_image) -> None:
        path = temp_dir / f"{name}.jpg"
        cv2.imwrite(str(path), candidate_image)
        candidates.append(path)

    gray = cv2.cvtColor(working_image, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    contrast = clahe.apply(gray)
    save_candidate("contrast", contrast)
    save_candidate("rotated_clockwise", cv2.rotate(working_image, cv2.ROTATE_90_CLOCKWISE))
    save_candidate(
        "rotated_counterclockwise",
        cv2.rotate(working_image, cv2.ROTATE_90_COUNTERCLOCKWISE),
    )
    save_candidate("contrast_rotated_clockwise", cv2.rotate(contrast, cv2.ROTATE_90_CLOCKWISE))
    save_candidate(
        "contrast_rotated_counterclockwise",
        cv2.rotate(contrast, cv2.ROTATE_90_COUNTERCLOCKWISE),
    )

    sharpened = cv2.GaussianBlur(contrast, (0, 0), 3)
    sharpened = cv2.addWeighted(contrast, 1.6, sharpened, -0.6, 0)
    save_candidate("sharpened", sharpened)

    _, threshold = cv2.threshold(
        contrast,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )
    save_candidate("threshold", threshold)

    height, width = working_image.shape[:2]
    center_lower = working_image[height // 2 : height, width // 5 : (width * 4) // 5]
    if center_lower.size:
        center_lower = cv2.resize(center_lower, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        save_candidate("center_lower", center_lower)

        gray = cv2.cvtColor(center_lower, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        contrast = clahe.apply(gray)
        save_candidate("center_lower_contrast", contrast)

    return candidates

def is_valid_ocr_text(text: str, min_length: int = 4) -> bool:
    """Check if OCR text has at least one substantial token, not just noise fragments."""
    cleaned = text.strip()
    if len(cleaned) < min_length:
        return False

    tokens = re.findall(r"[A-Za-z0-9]+", cleaned)
    if not tokens:
        return False

    long_tokens = [t for t in tokens if len(t) >= 4]
    if not long_tokens:
        return False

    total_chars = sum(len(t) for t in tokens)
    long_chars = sum(len(t) for t in long_tokens)
    if total_chars == 0 or (long_chars / total_chars) < 0.5:
        return False

    return True

def check_product_image(
    image_path: Path,
    model_path: Path,
    sony_keywords_path: Path,
    other_brand_keywords_path: Path,
    unknown_threshold: float,
    allow_cnn_without_ocr: bool,
) -> None:
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    sony_keywords = load_keywords(sony_keywords_path)
    other_brand_keywords = load_keywords(other_brand_keywords_path)

    print(f"Image: {image_path}")
    print("\nReading text from image...")
    ocr_text = read_text_from_image(image_path)
    normalized_ocr_text = normalize_text(ocr_text)

    print(f"OCR text: {ocr_text if ocr_text else '[no text detected]'}")

    sony_matches = find_keyword_matches(normalized_ocr_text, sony_keywords)
    other_brand_matches = find_keyword_matches(normalized_ocr_text, other_brand_keywords)

    if other_brand_matches:
        print("\nResult: Not our brand.")
        print(f"Detected other brand keyword(s): {', '.join(other_brand_matches)}")
        print("Please upload a clear and accurate Sony TV image.")
        return

    if sony_matches:
        print("\nResult: Sony text detected.")
        print(f"Detected Sony keyword(s): {', '.join(sony_matches)}")
        print("\nRunning CNN model for Sony TV model prediction...")
        predict_image(model_path, image_path, image_size=224, unknown_threshold=unknown_threshold)
        return

    print("\nResult: Brand/model text was not clearly detected.")
    if allow_cnn_without_ocr:
        print("Running CNN anyway because --allow-cnn-without-ocr was provided...")
        predict_image(model_path, image_path, image_size=224, unknown_threshold=unknown_threshold)
    else:
        print("Please upload a clearer image showing SONY/BRAVIA/model text or product label.")


def main() -> None:
    parser = argparse.ArgumentParser(description="OCR-first Sony TV checker connected with CNN model.")
    parser.add_argument("--image", required=True, type=Path, help="Image to check.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--sony-keywords", type=Path, default=DEFAULT_SONY_KEYWORDS)
    parser.add_argument("--other-brand-keywords", type=Path, default=DEFAULT_OTHER_BRAND_KEYWORDS)
    parser.add_argument("--unknown-threshold", type=float, default=DEFAULT_UNKNOWN_THRESHOLD)
    parser.add_argument(
        "--allow-cnn-without-ocr",
        action="store_true",
        help="Run CNN even when OCR does not read Sony/Bravia/model text.",
    )
    args = parser.parse_args()

    check_product_image(
        image_path=args.image,
        model_path=args.model,
        sony_keywords_path=args.sony_keywords,
        other_brand_keywords_path=args.other_brand_keywords,
        unknown_threshold=args.unknown_threshold,
        allow_cnn_without_ocr=args.allow_cnn_without_ocr,
    )


if __name__ == "__main__":
    main()
