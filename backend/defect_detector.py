from __future__ import annotations

import argparse
from pathlib import Path

try:
    from backend.train_product_cnn import evaluate_model, predict_image_result
except ImportError:
    from train_product_cnn import evaluate_model, predict_image_result


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DEFECT_MODEL_PATH = PROJECT_ROOT / "models" / "defect_model.keras"
DEFAULT_DEFECT_DATA_DIR = PROJECT_ROOT / "defective_image_dataset_cleaned"
DEFAULT_TEST_IMAGE = PROJECT_ROOT / "backend" / "test_images" / "sony_damage1.jpg"
DEFAULT_DEFECT_THRESHOLD = 0.60


def run_defect_check(
    image_path: Path,
    model_path: Path = DEFAULT_DEFECT_MODEL_PATH,
    image_size: int = 224,
    defect_threshold: float = DEFAULT_DEFECT_THRESHOLD,
) -> dict:
    return run_confirmed_defect_check(
        image_path=image_path,
        model_path=model_path,
        image_size=image_size,
        defect_threshold=defect_threshold,
    )


def skipped_defect_check(reason: str, defect_threshold: float = DEFAULT_DEFECT_THRESHOLD) -> dict:
    return {
        "error": None,
        "skipped": True,
        "reason": reason,
        "predictedClass": None,
        "confidence": None,
        "defectThreshold": defect_threshold,
        "isDefective": False,
        "isConfident": False,
        "topPredictions": [],
    }


def run_confirmed_defect_check(
    image_path: Path,
    model_path: Path = DEFAULT_DEFECT_MODEL_PATH,
    image_size: int = 224,
    defect_threshold: float = DEFAULT_DEFECT_THRESHOLD,
) -> dict:
    if not model_path.exists():
        return {
            "error": f"Defect model not found: {model_path}",
            "predictedClass": None,
            "confidence": None,
            "defectThreshold": defect_threshold,
            "isDefective": False,
            "isConfident": False,
            "topPredictions": [],
        }

    result = predict_image_result(
        model_path,
        image_path,
        image_size=image_size,
        unknown_threshold=defect_threshold,
    )
    predicted_class = str(result.get("predictedClass") or "").lower()
    confidence = result.get("confidence")
    is_confident = bool(result.get("isConfident"))
    is_good = predicted_class in {"good", "ok", "normal", "no_defect", "non_defective", "not_defective"}

    return {
        **result,
        "defectThreshold": defect_threshold,
        "isDefective": is_confident and not is_good and confidence is not None,
    }


def print_defect_result(result: dict) -> None:
    if result.get("error"):
        print(f"Defect check error: {result['error']}")
        return

    if result.get("skipped"):
        print(f"Defect check skipped: {result.get('reason', 'No reason provided.')}")
        return

    prediction = result.get("predictedClass") or "unknown"
    confidence = result.get("confidence")
    confidence_text = f"{confidence:.2%}" if isinstance(confidence, float) else "-"
    decision = "Defective" if result.get("isDefective") else "Good / no defect"

    print(f"Defect decision: {decision}")
    print(f"Predicted class: {prediction}")
    print(f"Confidence: {confidence_text}")
    print(f"Threshold: {result.get('defectThreshold', DEFAULT_DEFECT_THRESHOLD):.2%}")
    print("Class probabilities:")
    for prediction_result in result.get("topPredictions", []):
        class_confidence = prediction_result.get("confidence")
        class_confidence_text = f"{class_confidence:.2%}" if isinstance(class_confidence, float) else "-"
        print(f"  {prediction_result.get('className')}: {class_confidence_text}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate the defect CNN and check one image."
    )
    parser.add_argument("--image", type=Path, default=DEFAULT_TEST_IMAGE)
    parser.add_argument("--model", type=Path, default=DEFAULT_DEFECT_MODEL_PATH)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DEFECT_DATA_DIR)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--threshold", type=float, default=DEFAULT_DEFECT_THRESHOLD)
    parser.add_argument(
        "--skip-evaluation",
        action="store_true",
        help="Skip validation accuracy evaluation and only check the image.",
    )
    args = parser.parse_args()

    if not args.image.exists():
        parser.error(f"Image not found: {args.image}")

    if not args.skip_evaluation:
        print("Defect model validation")
        print("=======================")
        evaluate_model(
            model_path=args.model,
            data_dir=args.data_dir,
            image_size=args.image_size,
            batch_size=args.batch_size,
        )
        print()

    print("Defect image check")
    print("==================")
    print(f"Image: {args.image}")
    result = run_defect_check(
        image_path=args.image,
        model_path=args.model,
        image_size=args.image_size,
        defect_threshold=args.threshold,
    )
    print_defect_result(result)


if __name__ == "__main__":
    main()
