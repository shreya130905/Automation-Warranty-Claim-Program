from __future__ import annotations

import argparse
import re
from datetime import date, datetime
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd

try:
    from backend.product_ocr_checker import normalize_text, read_text_from_image
except ImportError:
    from product_ocr_checker import normalize_text, read_text_from_image


PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXCEL_FILE = PROJECT_ROOT / "excel" / "Warranty_Claim_Data.xlsx"
DEFAULT_USERS = ("Users", EXCEL_FILE)
DEFAULT_PRODUCTS = ("Products", EXCEL_FILE)
DEFAULT_PURCHASES = ("Purchases", EXCEL_FILE)


def read_csv(source) -> pd.DataFrame:
    sheet_name, path = source
    if not path.exists():
        raise FileNotFoundError(f"Excel file not found: {path}")
    try:
        return pd.read_excel(path, sheet_name=sheet_name, engine="openpyxl")
    except ImportError as exc:
        raise RuntimeError(
            "openpyxl is required to read the Excel workbook. "
            "Install it with: python -m pip install openpyxl"
        ) from exc


def clean(value: object) -> str:
    return normalize_text(str(value))


def compact(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).lower())


def ocr_compact(value: object) -> str:
    return compact(value).replace("o", "0")


def model_ocr_match_score(candidate: str, normalized_text: str, compact_text: str) -> int:
    candidate_clean = clean(candidate)
    candidate_compact = compact(candidate)
    if len(candidate_compact) < 3:
        return 0
    if candidate_clean in normalized_text or candidate_compact in compact_text:
        return 3

    candidate_ocr_compact = ocr_compact(candidate)
    if candidate_ocr_compact in ocr_compact(compact_text):
        return 2

    if " " not in candidate_clean and 3 <= len(candidate_compact) <= 8:
        fuzzy_match = any(
            abs(len(token) - len(candidate_compact)) <= 1
            and SequenceMatcher(None, ocr_compact(token), candidate_ocr_compact).ratio() >= 0.75
            for token in normalized_text.split()
        )
        if fuzzy_match:
            return 1

    return 0


def extract_product_id(text: str) -> str | None:
    match = re.search(r"\bsony\s*[-_ ]?\s*(\d{1,5})\b", text, flags=re.IGNORECASE)
    if match:
        return f"SONY{int(match.group(1)):03d}"
    return None


def extract_serial_number(text: str) -> str | None:
    match = re.search(
        r"\b(?:serial|s\s*/?\s*n|sr\s*no)\s*[:#-]?\s*([a-z0-9-]{5,})\b",
        text,
        flags=re.IGNORECASE,
    )
    return match.group(1).upper() if match else None


def parse_record_date(value: object) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return datetime.strptime(str(value).split()[0], "%Y-%m-%d").date()


def detect_product_details_from_ocr(
    ocr_text: str,
    products: pd.DataFrame,
    purchases: pd.DataFrame,
) -> tuple[str | None, str | None, str | None]:
    normalized_text = clean(ocr_text)
    compact_text = compact(ocr_text)

    product_id = extract_product_id(ocr_text)
    serial_number = extract_serial_number(ocr_text)

    if not product_id:
        for candidate in products["product_id"].dropna().astype(str):
            if clean(candidate) in normalized_text or compact(candidate) in compact_text:
                product_id = candidate
                break

    model_candidates = pd.concat(
        [products["model_name"], purchases["model_name"]],
        ignore_index=True,
    ).dropna().astype(str).drop_duplicates()
    model_candidates = sorted(model_candidates, key=lambda value: len(compact(value)), reverse=True)

    model_name = None
    model_score = 0
    for candidate in model_candidates:
        score = model_ocr_match_score(candidate, normalized_text, compact_text)
        if score > model_score:
            model_name = candidate
            model_score = score
            if score == 3:
                break

    return product_id, model_name, serial_number


def find_user(
    users: pd.DataFrame,
    user_id: str | None,
    name: str | None,
    phone: str | None,
    email: str | None,
) -> pd.DataFrame:
    matches = users.copy()
    if user_id:
        matches = matches[matches["user_id"].map(clean) == clean(user_id)]
    if name:
        matches = matches[matches["name"].map(clean).str.contains(clean(name), na=False)]
    if phone:
        matches = matches[matches["phone"].astype(str).str.contains(str(phone), na=False)]
    if email:
        matches = matches[matches["email"].map(clean).str.contains(clean(email), na=False)]
    return matches


def find_purchase(
    purchases: pd.DataFrame,
    user_ids: set[str],
    product_id: str | None,
    model_name: str | None,
) -> pd.DataFrame:
    matches = purchases.copy()
    if user_ids:
        matches = matches[matches["user_id"].isin(user_ids)]
    if model_name:
        matches = matches[matches["model_name"].map(clean).str.contains(clean(model_name), na=False)]
    elif product_id:
        matches = matches[matches["product_id"].map(clean) == clean(product_id)]
    return matches


def print_warranty_result(row: pd.Series, user: pd.Series | None, product: pd.Series | None) -> None:
    today = date.today()
    purchase_date = parse_record_date(row["purchase_date"])
    warranty_end = parse_record_date(row["warranty_end"])
    is_active = warranty_end >= today

    print("\nWarranty result")
    print("----------------")
    if user is not None:
        print(f"Customer name: {user['name']}")
        print(f"Customer phone: {user['phone']}")
        print(f"Customer email: {user['email']}")
    print(f"Purchase ID: {row['purchase_id']}")
    print(f"Product ID: {row['product_id']}")
    print(f"Model number/name: {row['model_name']}")
    if product is not None:
        print(f"Brand: {product['brand']}")
        print(f"Category: {product['category']}")
        print(f"Model warranty period: {product['warranty_years']} year(s)")
    print(f"Purchase date: {purchase_date}")
    print(f"Warranty valid up to: {warranty_end}")

    if is_active:
        days_left = (warranty_end - today).days
        print(f"Status: Warranty is active. {days_left} day(s) left.")
        print("Message: Claim your warranty now.")
    else:
        expired_days = (today - warranty_end).days
        print(f"Status: Warranty is expired. Expired {expired_days} day(s) ago.")


def print_product_master(product: pd.Series) -> None:
    print("\nProduct master detail")
    print("---------------------")
    print(f"Product ID: {product['product_id']}")
    print(f"Brand: {product['brand']}")
    print(f"Model name: {product['model_name']}")
    print(f"Category: {product['category']}")
    print(f"Launch year: {product['launch_year']}")
    print(f"Warranty period: {product['warranty_years']} year(s)")


def print_related_records(purchases: pd.DataFrame, users: pd.DataFrame, products: pd.DataFrame) -> None:
    if purchases.empty:
        return

    related = (
        purchases.merge(users, on="user_id", how="left")
        .merge(
            products[["product_id", "brand", "category", "launch_year", "warranty_years"]],
            on="product_id",
            how="left",
        )
    )
    columns = [
        "purchase_id",
        "user_id",
        "name",
        "phone",
        "email",
        "product_id",
        "model_name",
        "brand",
        "category",
        "purchase_date",
        "warranty_years",
        "warranty_end",
    ]

    print("\nAll related Excel records")
    print("-----------------------")
    print(related[columns].to_string(index=False))


def check_warranty(
    users_path: Path,
    products_path: Path,
    purchases_path: Path,
    user_id: str | None,
    name: str | None,
    phone: str | None,
    email: str | None,
    product_id: str | None,
    model_name: str | None,
    image: Path | None,
) -> None:
    users = read_csv(users_path)
    products = read_csv(products_path)
    purchases = read_csv(purchases_path)

    ocr_text = ""
    serial_number = None
    if image:
        print(f"Reading product details from image: {image}")
        ocr_text = read_text_from_image(image)
        print(f"OCR text: {ocr_text if ocr_text else '[no text detected]'}")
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

    user_matches = find_user(users, user_id, name, phone, email)
    if user_matches.empty and any([user_id, name, phone, email]):
        print("\nNo customer found with given details.")
        return

    user_ids = set(user_matches["user_id"]) if not user_matches.empty else set()
    purchase_matches = find_purchase(purchases, user_ids, product_id, model_name)

    if purchase_matches.empty:
        print("\nNo matching purchase/warranty record found.")
        print("Try entering customer phone/email and exact product ID or model number.")
        if product_id:
            product_row = products[products["product_id"].map(clean) == clean(product_id)]
            if not product_row.empty:
                print_product_master(product_row.iloc[0])
        if ocr_text:
            print(f"OCR text used for search: {ocr_text}")
        if serial_number:
            print("Note: serial number was detected, but this CSV does not currently have a serial number column.")
        return

    print(f"\nMatching records found: {len(purchase_matches)}")
    if len(purchase_matches) > 1 and not any([user_id, name, phone, email]):
        print("Multiple customers have this model/product.")
        print("Please enter customer user ID, phone, email, or name to get one exact warranty record.")
        print_related_records(purchase_matches, users, products)
        return

    first_product_id = str(purchase_matches.iloc[0]["product_id"])
    product_master = products[products["product_id"].map(clean) == clean(first_product_id)]
    if product_id and not product_master.empty:
        print_product_master(product_master.iloc[0])

    print_related_records(purchase_matches, users, products)

    for _, purchase in purchase_matches.head(5).iterrows():
        user_row = users[users["user_id"] == purchase["user_id"]]
        product_row = products[products["product_id"].map(clean) == clean(purchase["product_id"])]
        print_warranty_result(
            purchase,
            user_row.iloc[0] if not user_row.empty else None,
            product_row.iloc[0] if not product_row.empty else None,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Check customer product warranty from Excel records.")
    parser.add_argument("--user-id", help="Customer user ID, e.g. U039.")
    parser.add_argument("--name", help="Customer name.")
    parser.add_argument("--phone", help="Customer phone number.")
    parser.add_argument("--email", help="Customer email.")
    parser.add_argument("--product-id", help="Optional product ID fallback, e.g. SONY026.")
    parser.add_argument("--model-name", help="Preferred model number/name, e.g. A80L or BRAVIA 2.")
    parser.add_argument("--image", type=Path, help="Optional image containing product ID/model text.")
    parser.add_argument("--users", type=Path, default=DEFAULT_USERS)
    parser.add_argument("--products", type=Path, default=DEFAULT_PRODUCTS)
    parser.add_argument("--purchases", type=Path, default=DEFAULT_PURCHASES)
    args = parser.parse_args()

    check_warranty(
        users_path=args.users,
        products_path=args.products,
        purchases_path=args.purchases,
        user_id=args.user_id,
        name=args.name,
        phone=args.phone,
        email=args.email,
        product_id=args.product_id,
        model_name=args.model_name,
        image=args.image,
    )


if __name__ == "__main__":
    main()
