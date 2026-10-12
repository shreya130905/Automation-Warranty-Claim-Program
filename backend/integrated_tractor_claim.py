from __future__ import annotations

import argparse
from pathlib import Path

try:
    from backend.model_predictor import (
        check_escorts_product,
        classify_brand,
        BRAND_CONFIDENCE_THRESHOLD,
    )
    from backend.product_ocr_checker import read_text_from_image
    from backend.warranty_claim_checker import (
        DEFAULT_PRODUCTS,
        DEFAULT_PURCHASES,
        DEFAULT_USERS,
        check_warranty,
        detect_product_details_from_ocr,
        read_csv,
    )
except ImportError:
    from model_predictor import (
        check_escorts_product,
        classify_brand,
        BRAND_CONFIDENCE_THRESHOLD,
    )
    from product_ocr_checker import read_text_from_image
    from warranty_claim_checker import (
        DEFAULT_PRODUCTS,
        DEFAULT_PURCHASES,
        DEFAULT_USERS,
        check_warranty,
        detect_product_details_from_ocr,
        read_csv,
    )


def integrated_tractor_claim_check(
    image: Path | None,
    user_id: str | None,
    name: str | None,
    phone: str | None,
    email: str | None,
    model_name: str | None,
    product_id: str | None,
) -> None:
    if image:
        print("Step 1: Escorts product verification (CNN #1)")
        print("-----------------------------------------------")
        is_escorts, escorts_confidence = check_escorts_product(str(image))
        print(f"Is Escorts product: {is_escorts} (confidence: {escorts_confidence:.2f})")

        if not is_escorts:
            print("\nFinal result")
            print("------------")
            print("Not our brand.")
            print("This does not appear to be an Escorts Kubota product.")
            return

        print("\nStep 2: Brand + series classification (CNN #2)")
        print("-------------------------------------------------")
        brand_series, brand_confidence = classify_brand(str(image))
        print(f"Predicted: {brand_series} (confidence: {brand_confidence:.2f})")

        if brand_confidence < BRAND_CONFIDENCE_THRESHOLD:
            print("\nFinal result")
            print("------------")
            print("Low classification confidence — routing to manual review.")
            print(f"Best guess: {brand_series} ({brand_confidence:.2f})")
            return

        print("\nStep 3: OCR extraction")
        print("------------------------")
        ocr_text = read_text_from_image(image)
        print(f"OCR text: {ocr_text if ocr_text else '[no text detected]'}")

        products = read_csv(DEFAULT_PRODUCTS)
        purchases = read_csv(DEFAULT_PURCHASES)
        detected_product_id, detected_model_name, serial_number = detect_product_details_from_ocr(
            ocr_text,
            products,
            purchases,
        )
        product_id = product_id or detected_product_id
        model_name = model_name or detected_model_name or brand_series

        if product_id:
            print(f"Detected product ID: {product_id}")
        if model_name:
            print(f"Detected model name/number: {model_name}")
        if serial_number:
            print(f"Detected serial number: {serial_number}")

        if not serial_number and not user_id and not product_id:
            print("\nFinal result")
            print("------------")
            print("Serial number not clearly detected and no fallback ID given.")
            print("Routing to manual review.")
            return

    print("\nStep 4: Warranty check")
    print("------------------------")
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
        description="Integrated Escorts Kubota tractor claim backend pipeline.")
    parser.add_argument("--image", type=Path, help="Tractor photo.")
    parser.add_argument("--user-id", help="Customer user ID.")
    parser.add_argument("--name", help="Customer name.")
    parser.add_argument("--phone", help="Customer phone.")
    parser.add_argument("--email", help="Customer email.")
    parser.add_argument("--model-name", help="Model/series name fallback.")
    parser.add_argument("--product-id", help="Optional product ID fallback.")
    args = parser.parse_args()

    integrated_tractor_claim_check(
        image=args.image,
        user_id=args.user_id,
        name=args.name,
        phone=args.phone,
        email=args.email,
        model_name=args.model_name,
        product_id=args.product_id,
    )


if __name__ == "__main__":
    main()