from __future__ import annotations

import argparse
from pathlib import Path

try:
    from backend.product_ocr_checker import (
        DEFAULT_OTHER_BRAND_KEYWORDS,
        DEFAULT_SONY_KEYWORDS,
        find_keyword_matches,
        load_keywords,
        normalize_text,
        read_text_from_image,
    )
    from backend.train_product_cnn import DEFAULT_MODEL_PATH, predict_image
    from backend.warranty_claim_checker import (
        DEFAULT_PRODUCTS,
        DEFAULT_PURCHASES,
        DEFAULT_USERS,
        check_warranty,
        detect_product_details_from_ocr,
        read_csv,
    )
except ImportError:
    from product_ocr_checker import (
        DEFAULT_OTHER_BRAND_KEYWORDS,
        DEFAULT_SONY_KEYWORDS,
        find_keyword_matches,
        load_keywords,
        normalize_text,
        read_text_from_image,
    )
    from train_product_cnn import DEFAULT_MODEL_PATH, predict_image
    from warranty_claim_checker import (
        DEFAULT_PRODUCTS,
        DEFAULT_PURCHASES,
        DEFAULT_USERS,
        check_warranty,
        detect_product_details_from_ocr,
        read_csv,
    )


DEFAULT_UNKNOWN_THRESHOLD = 0.60


def integrated_claim_check(
    image: Path | None,
    user_id: str | None,
    name: str | None,
    phone: str | None,
    email: str | None,
    model_name: str | None,
    product_id: str | None,
    run_cnn: bool,
    allow_without_sony_text: bool,
) -> None:
    if image:
        print("Step 1: OCR and brand check")
        print("---------------------------")
        print(f"Image: {image}")
        ocr_text = read_text_from_image(image)
        print(f"OCR text: {ocr_text if ocr_text else '[no text detected]'}")

        sony_matches = find_keyword_matches(normalize_text(
            ocr_text), load_keywords(DEFAULT_SONY_KEYWORDS))
        other_matches = find_keyword_matches(normalize_text(
            ocr_text), load_keywords(DEFAULT_OTHER_BRAND_KEYWORDS))

        if other_matches:
            print("\nFinal result")
            print("------------")
            print("Not our brand.")
            print(
                f"Detected other brand keyword(s): {', '.join(other_matches)}")
            print("Please upload a clear and accurate Sony TV image.")
            return

        if not sony_matches and not allow_without_sony_text and not user_id:
            print("\nFinal result")
            print("------------")
            print("Brand/model text was not clearly detected.")
            print("Please upload a clearer image showing SONY/BRAVIA/model label.")
            return

        if not sony_matches and user_id:
            print("Brand/model text was not clearly detected.")
            print("Continuing with user ID warranty lookup.")

        if sony_matches:
            print(f"Detected Sony keyword(s): {', '.join(sony_matches)}")

        products = read_csv(DEFAULT_PRODUCTS)
        purchases = read_csv(DEFAULT_PURCHASES)
        detected_product_id, detected_model_name, serial_number = detect_product_details_from_ocr(
            ocr_text,
            products,
            purchases,
        )
        product_id = product_id or detected_product_id
        model_name = model_name or detected_model_name

        if product_id:
            print(f"Detected product ID: {product_id}")
        if model_name:
            print(f"Detected model name/number: {model_name}")
        if serial_number:
            print(f"Detected serial number: {serial_number}")

        if run_cnn:
            print("\nStep 2: CNN visual check")
            print("------------------------")
            predict_image(DEFAULT_MODEL_PATH, image, image_size=224,
                          unknown_threshold=DEFAULT_UNKNOWN_THRESHOLD)

    print("\nStep 3: Warranty check")
    print("----------------------")
    check_warranty(
        users_path=DEFAULT_USERS,
        products_path=DEFAULT_PRODUCTS,
        purchases_path=DEFAULT_PURCHASES,
        user_id=user_id,
        name=name,
        phone=phone,
        email=email,
        product_id=product_id,
        model_name=model_name,
        image=None,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Integrated Sony product claim backend pipeline.")
    parser.add_argument("--image", type=Path, help="TV label/front image.")
    parser.add_argument("--user-id", help="Customer user ID, e.g. U039.")
    parser.add_argument("--name", help="Customer name.")
    parser.add_argument("--phone", help="Customer phone.")
    parser.add_argument("--email", help="Customer email.")
    parser.add_argument("--model-name", help="Model number/name, e.g. A80L.")
    parser.add_argument(
        "--product-id", help="Optional product ID fallback, e.g. SONY001.")
    parser.add_argument("--run-cnn", action="store_true",
                        help="Run CNN visual model check after OCR.")
    parser.add_argument(
        "--allow-without-sony-text",
        action="store_true",
        help="Continue to warranty lookup even when OCR does not detect Sony text.",
    )
    args = parser.parse_args()

    integrated_claim_check(
        image=args.image,
        user_id=args.user_id,
        name=args.name,
        phone=args.phone,
        email=args.email,
        model_name=args.model_name,
        product_id=args.product_id,
        run_cnn=args.run_cnn,
        allow_without_sony_text=args.allow_without_sony_text,
    )


if __name__ == "__main__":
    main()
