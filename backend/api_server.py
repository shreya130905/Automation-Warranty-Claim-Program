from __future__ import annotations

import json
import mimetypes
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from datetime import date, datetime
from email.message import EmailMessage
from email.parser import BytesParser
from email.policy import default
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from typing import Any, cast
from urllib.parse import parse_qs, unquote, urlparse

try:
    from backend.product_ocr_checker import (
        DEFAULT_OTHER_BRAND_KEYWORDS,
        DEFAULT_SONY_KEYWORDS,
        find_keyword_matches,
        load_keywords,
        normalize_text,
        read_text_from_image,
        clean_ocr_text,
    )
    from backend.train_product_cnn import DEFAULT_MODEL_PATH, predict_image_result
    from backend.defect_detector import run_confirmed_defect_check, skipped_defect_check
    from backend.warranty_claim_checker import (
        DEFAULT_PRODUCTS,
        DEFAULT_PURCHASES,
        DEFAULT_USERS,
        EXCEL_FILE,
        detect_product_details_from_ocr,
        read_csv,
    )
except ModuleNotFoundError as exc:
    if exc.name != "backend":
        raise

    from product_ocr_checker import (
        DEFAULT_OTHER_BRAND_KEYWORDS,
        DEFAULT_SONY_KEYWORDS,
        find_keyword_matches,
        load_keywords,
        normalize_text,
        read_text_from_image,
        clean_ocr_text,
    )
    from train_product_cnn import DEFAULT_MODEL_PATH, predict_image_result
    from defect_detector import run_confirmed_defect_check, skipped_defect_check
    from warranty_claim_checker import (
        DEFAULT_PRODUCTS,
        DEFAULT_PURCHASES,
        DEFAULT_USERS,
        EXCEL_FILE,
        detect_product_details_from_ocr,
        read_csv,
    )

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"
ASSETS_DIR = PROJECT_ROOT / "assets"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
CLAIM_HISTORY_SHEET = "ClaimHistory"
CLAIM_HISTORY_HEADERS = [
    "claim_id",
    "checked_at",
    "user_id",
    "purchase_id",
    "product_id",
    "model_name",
    "uploaded_image_name",
    "decision_status",
    "approved",
    "decision_title",
    "decision_reason",
    "warranty_days_left",
    "ocr_text",
    "detected_product_id",
    "detected_model_name",
    "serial_number",
    "product_cnn_prediction",
    "product_cnn_confidence",
    "defect_cnn_prediction",
    "defect_cnn_confidence",
]
CLAIM_HISTORY_LOCK = Lock()


@dataclass(frozen=True)
class UploadedFile:
    filename: str
    data: bytes


def decoded_payload_bytes(payload: Any) -> bytes:
    if payload is None:
        return b""
    if isinstance(payload, bytes):
        return payload
    if isinstance(payload, str):
        return payload.encode("utf-8")
    return b""


class ClaimApiHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        request_path = unquote(urlparse(self.path).path)
        # Serve frontend static pages
        if request_path in {"/", "/index.html"}:
            self.send_file(FRONTEND_DIR / "index.html")
            return
        if request_path in {"/app.js", "/styles.css"}:
            self.send_file(FRONTEND_DIR / request_path.lstrip("/"))
            return
        if request_path.startswith("/assets/"):
            self.send_file(ASSETS_DIR / request_path.removeprefix("/assets/"))
            return

        # API: return claim history from Excel workbook
        if request_path == "/api/claim-history":
            try:
                history_payload = read_claim_history()
                self.send_json(history_payload)
            except Exception as exc:
                self.send_json({"error": str(exc), "history": []}, status=500)
            return

        self.send_error(404, "Not found")

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.send_cors_headers()
        self.end_headers()

    def do_POST(self) -> None:
        print("POST request received")
        if self.path != "/api/check-claim":
            self.send_json({"error": "Not found"}, status=404)
            return

        try:
            fields, files = self.read_form_data()
            user_id = fields.get("user_id", "").strip()
            purchase_id = fields.get("purchase_id", "").strip()
            image_item = files.get("image")

            if not user_id:
                self.send_json({"error": "User ID is required."}, status=400)
                return
            if not purchase_id:
                self.send_json({"error": "Purchase ID is required."}, status=400)
                return
            if image_item is None or not image_item.filename:
                self.send_json({"error": "Image is required."}, status=400)
                return
            if len(image_item.data) > MAX_UPLOAD_BYTES:
                self.send_json({"error": "Image is too large. Please upload an image under 10 MB."}, status=400)
                return

            suffix = Path(image_item.filename).suffix or ".jpg"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as upload:
                upload.write(image_item.data)
                image_path = Path(upload.name)

            try:
                result = run_claim_pipeline(user_id=user_id, purchase_id=purchase_id, image_path=image_path)
                print("Calling save_claim_history...")
                history_result = save_claim_history(
                    
                    result=result,
                    requested_user_id=user_id,
                    requested_purchase_id=purchase_id,
                    uploaded_image_name=image_item.filename,
                )
                print(history_result)
                result["claimHistory"] = history_result
            finally:
                image_path.unlink(missing_ok=True)

            self.send_json(result)
        except Exception as exc:
            self.send_json({"error": str(exc)}, status=500)

    def read_form_data(self) -> tuple[dict[str, str], dict[str, UploadedFile]]:
        content_length = int(self.headers.get("Content-Length", "0") or "0")
        if content_length <= 0:
            return {}, {}
        if content_length > MAX_UPLOAD_BYTES + 1024 * 1024:
            raise ValueError("Request is too large. Please upload an image under 10 MB.")

        content_type = self.headers.get("Content-Type", "")
        body = self.rfile.read(content_length)

        if content_type.startswith("application/x-www-form-urlencoded"):
            parsed = parse_qs(body.decode("utf-8", errors="replace"), keep_blank_values=True)
            return {key: values[0] if values else "" for key, values in parsed.items()}, {}

        if not content_type.startswith("multipart/form-data"):
            raise ValueError("Unsupported form type. Please submit multipart form data.")

        message_bytes = (
            f"Content-Type: {content_type}\r\n"
            "MIME-Version: 1.0\r\n\r\n"
        ).encode("utf-8") + body
        message = cast(EmailMessage, BytesParser(policy=default).parsebytes(message_bytes))

        fields: dict[str, str] = {}
        files: dict[str, UploadedFile] = {}
        for part in message.iter_parts():
            name_param = part.get_param("name", header="content-disposition")
            if not isinstance(name_param, str) or not name_param:
                continue
            name = name_param

            filename = part.get_filename()
            payload = decoded_payload_bytes(part.get_payload(decode=True))
            if filename is None:
                charset = part.get_content_charset() or "utf-8"
                fields[name] = payload.decode(charset, errors="replace")
            else:
                files[name] = UploadedFile(filename=filename, data=payload)

        return fields, files

    def send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload, default=str).encode("utf-8")
        self.send_response(status)
        self.send_cors_headers()
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_file(self, path: Path) -> None:
        try:
            resolved_path = path.resolve(strict=True)
        except FileNotFoundError:
            self.send_error(404, "File not found")
            return

        allowed_roots = (FRONTEND_DIR.resolve(), ASSETS_DIR.resolve())
        if not any(resolved_path == root or root in resolved_path.parents for root in allowed_roots):
            self.send_error(403, "Forbidden")
            return

        content = resolved_path.read_bytes()
        content_type, _ = mimetypes.guess_type(resolved_path.name)
        self.send_response(200)
        self.send_header("Content-Type", content_type or "application/octet-stream")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(content)

    def send_cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")


def run_claim_pipeline(user_id: str, purchase_id: str, image_path: Path) -> dict:
    upload_size = image_path.stat().st_size
    if upload_size == 0:
        return {"error": "Uploaded image is empty. Please choose the image again."}

    users = read_csv(DEFAULT_USERS)
    products = read_csv(DEFAULT_PRODUCTS)
    purchases = read_csv(DEFAULT_PURCHASES)

    user_matches = users[users["user_id"].str.upper() == user_id.upper()]
    if user_matches.empty:
        return {"error": f"No user record exists for {user_id}."}

    purchase_matches = purchases[purchases["purchase_id"].str.upper() == purchase_id.upper()]
    if purchase_matches.empty:
        return {"error": f"No purchase or warranty record exists for {purchase_id}."}

    if str(purchase_matches.iloc[0]["user_id"]).upper() != user_id.upper():
        return {"error": f"Purchase ID {purchase_id} does not belong to user ID {user_id}."}

    user = user_matches.iloc[0]

    ocr_text = read_ocr_text(image_path)
    detected_product_id, detected_model_name, serial_number = detect_product_details_from_ocr(
        ocr_text,
        products,
        purchases,
    )
    purchase = purchase_matches.iloc[0]
    product_matches = products[products["product_id"] == purchase["product_id"]]
    product = product_matches.iloc[0] if not product_matches.empty else None

    normalized_text = normalize_text(ocr_text)
    sony_matches = find_keyword_matches(normalized_text, load_keywords(DEFAULT_SONY_KEYWORDS))
    other_brand_matches = find_keyword_matches(
        normalized_text,
        load_keywords(DEFAULT_OTHER_BRAND_KEYWORDS),
    )

    if other_brand_matches:
        cnn_result = skipped_product_check("Other brand detected by OCR.")
    else:
        cnn_result = run_cnn_check(image_path)

    company_product_confirmed = (
        not other_brand_matches
        and (bool(sony_matches) or bool(cnn_result.get("isConfident")))
    )
    warranty_end = parse_record_date(purchase["warranty_end"])
    days_left = (warranty_end - date.today()).days
    expected_model = str(purchase["model_name"])
    expected_product_id = str(purchase["product_id"])
    product_id_match = (
        detected_product_id is not None
        and normalize_text(detected_product_id) == normalize_text(expected_product_id)
    )
    model_match = (
        detected_model_name is not None
        and normalize_text(detected_model_name) == normalize_text(expected_model)
    )
    cnn_model_match = (
        bool(cnn_result.get("isConfident"))
        and normalize_text(cnn_result.get("predictedClass") or "") == normalize_text(expected_model)
    )
    image_matches_user_product = product_id_match or model_match or cnn_model_match

    if other_brand_matches:
        defect_result = skipped_defect_check("Other brand detected by OCR.")
    elif not cnn_result.get("isConfident"):
        defect_result = skipped_defect_check("Product model CNN was not confirmed.")
    elif not company_product_confirmed:
        defect_result = skipped_defect_check("Company product was not confirmed.")
    elif not image_matches_user_product:
        defect_result = skipped_defect_check("Uploaded image does not match the user warranty record.")
    elif days_left < 0:
        defect_result = skipped_defect_check("Warranty is expired.")
    else:
        defect_result = run_confirmed_defect_check(image_path)

    decision = build_decision(
        ocr_text=ocr_text,
        sony_matches=sony_matches,
        other_brand_matches=other_brand_matches,
        detected_model_name=detected_model_name,
        expected_model=expected_model,
        detected_product_id=detected_product_id,
        expected_product_id=expected_product_id,
        image_matches_user_product=image_matches_user_product,
        warranty_active=days_left >= 0,
        days_left=days_left,
        cnn_result=cnn_result,
        defect_result=defect_result,
        company_product_confirmed=company_product_confirmed,
    )
    print("Pipeline finished")

    return {
        "user": series_to_dict(user),
        "purchase": series_to_dict(purchase),
        "product": series_to_dict(product) if product is not None else None,
        "decision": decision,
        "warranty": {
            "active": days_left >= 0,
            "daysLeft": days_left,
        },
        "ocr": {
            "text": ocr_text or "[no text detected]",
            "uploadedBytes": upload_size,
            "sonyMatches": sony_matches,
            "otherBrandMatches": other_brand_matches,
            "detectedProductId": detected_product_id,
            "detectedModelName": detected_model_name,
            "serialNumber": serial_number,
            "modelPipeline": (
                image_match_message(
                    expected_model=expected_model,
                    expected_product_id=expected_product_id,
                    detected_model_name=detected_model_name,
                    detected_product_id=detected_product_id,
                    cnn_result=cnn_result,
                    cnn_model_match=cnn_model_match,
                    image_matches_user_product=image_matches_user_product,
                )
            ),
            "matchMethods": {
                "ocrProductId": product_id_match,
                "ocrModel": model_match,
                "cnnModel": cnn_model_match,
            },
        },
        "cnn": cnn_result,
        "defect": defect_result,
        "companyProduct": {
            "confirmed": company_product_confirmed,
            "method": (
                "ocr"
                if sony_matches
                else "product_cnn"
                if cnn_result.get("isConfident")
                else None
            ),
        },
}


def parse_record_date(value: Any) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return datetime.strptime(str(value).split()[0], "%Y-%m-%d").date()


def image_match_message(
    expected_model: str,
    expected_product_id: str,
    detected_model_name: str | None,
    detected_product_id: str | None,
    cnn_result: dict,
    cnn_model_match: bool,
    image_matches_user_product: bool,
) -> str:
    if detected_product_id:
        detected = detected_product_id
    elif detected_model_name:
        detected = detected_model_name
    elif cnn_result.get("isConfident") and cnn_result.get("predictedClass"):
        detected = f"{cnn_result['predictedClass']} by product CNN"
    else:
        detected = "unknown product"

    if image_matches_user_product:
        if cnn_model_match and not detected_model_name and not detected_product_id:
            return f"Image product matches user warranty record by product CNN: {expected_model}."
        return f"Image product matches user warranty record: {expected_model} / {expected_product_id}."

    return (
        f"Image shows {detected}, "
        f"but user warranty record expects {expected_model} / {expected_product_id}."
    )


def read_ocr_text(image_path: Path) -> str:
    text = read_text_from_image(image_path)
    if text.strip():
        return clean_ocr_text(text)
    isolated_text = read_ocr_text_isolated(image_path)
    return clean_ocr_text(isolated_text or text)


def read_ocr_text_isolated(image_path: Path) -> str:
    code = (
        "from pathlib import Path; "
        "from backend.product_ocr_checker import read_text_from_image; "
        f"print(read_text_from_image(Path({str(image_path)!r})))"
    )
    try:
        completed = subprocess.run(
            [sys.executable, "-c", code],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""

    if completed.returncode != 0:
        return ""

    lines = [
        line.strip()
        for line in completed.stdout.splitlines()
        if line.strip()
        and not line.startswith("Using CPU.")
        and not line.startswith("Note:")
        and not line.startswith("EasyOCR/")
        and not line.startswith("Tesseract OCR fallback")
    ]
    return " ".join(dict.fromkeys(lines)).strip()


def skipped_product_check(reason: str) -> dict:
    return {
        "error": None,
        "skipped": True,
        "reason": reason,
        "predictedClass": None,
        "confidence": None,
        "unknownThreshold": 0.60,
        "isConfident": False,
        "topPredictions": [],
    }


def run_cnn_check(image_path: Path) -> dict:
    try:
        return predict_image_result(
            DEFAULT_MODEL_PATH,
            image_path,
            image_size=224,
            unknown_threshold=0.60,
        )
    except Exception as exc:
        return {
            "error": str(exc),
            "predictedClass": None,
            "confidence": None,
            "isConfident": False,
            "topPredictions": [],
        }


def build_decision(
    ocr_text: str,
    sony_matches: list[str],
    other_brand_matches: list[str],
    detected_model_name: str | None,
    expected_model: str,
    detected_product_id: str | None,
    expected_product_id: str,
    image_matches_user_product: bool,
    warranty_active: bool,
    days_left: int,
    cnn_result: dict,
    defect_result: dict,
    company_product_confirmed: bool,
) -> dict:
    if other_brand_matches:
        return {
            "status": "not_company",
            "approved": False,
            "title": "Not our company product",
            "message": f"Detected other brand keyword(s): {', '.join(other_brand_matches)}.",
        }

    if not ocr_text.strip() and not company_product_confirmed:
        return {
            "status": "ocr_unreadable",
            "approved": False,
            "title": "OCR text not detected",
            "message": "Please upload a clearer product label image with Sony, Bravia, model, or serial text visible.",
        }

    if not sony_matches and not company_product_confirmed:
        return {
            "status": "not_company",
            "approved": False,
            "title": "Not our company product",
            "message": "OCR did not detect Sony or Bravia text in the uploaded image.",
        }

    if not image_matches_user_product:
        detected = detected_model_name or detected_product_id or "unknown product"
        return {
            "status": "not_user_product",
            "approved": False,
            "title": "Not your product",
            "message": f"Uploaded image shows {detected}, but this user record expects {expected_model} / {expected_product_id}.",
        }

    if not warranty_active:
        return {
            "status": "warranty_expired",
            "approved": False,
            "title": "Warranty expired",
            "message": f"Product matched, but warranty expired {abs(days_left)} day(s) ago.",
        }

    if cnn_result.get("error"):
        return {
            "status": "product_cnn_unavailable",
            "approved": False,
            "title": "Product CNN unavailable",
            "message": f"Product model CNN could not run: {cnn_result.get('error')}",
        }

    if not cnn_result.get("isConfident"):
        return {
            "status": "product_model_not_confirmed",
            "approved": False,
            "title": "Product model not confirmed",
            "message": "Warranty record matched, but the product CNN was not confident enough to confirm the model.",
        }

    if defect_result.get("error"):
        return {
            "status": "defect_cnn_unavailable",
            "approved": False,
            "title": "Defect CNN unavailable",
            "message": f"Product model confirmed, but defect CNN could not run: {defect_result.get('error')}",
        }

    if defect_result.get("skipped"):
        return {
            "status": "defect_check_skipped",
            "approved": False,
            "title": "Defect check skipped",
            "message": defect_result.get("reason") or "Defect CNN was not run.",
        }

    if not defect_result.get("isConfident"):
        return {
            "status": "defect_not_confirmed",
            "approved": False,
            "title": "Defect not confirmed",
            "message": "Product model confirmed, but the defect CNN was not confident enough.",
        }

    if not defect_result.get("isDefective"):
        return {
            "status": "no_defect_detected",
            "approved": False,
            "title": "No defect detected",
            "message": "Product model and warranty matched, but the defect CNN classified the image as non-defective.",
        }

    return {
        "status": "approved_for_review",
        "approved": True,
        "title": "Defect detected",
        "message": f"Product, warranty, and defect checks passed. {days_left} day(s) left.",
    }


def series_to_dict(row) -> dict:
    return {key: "" if value != value else value for key, value in row.to_dict().items()}


def save_claim_history(
    result: dict,
    requested_user_id: str,
    requested_purchase_id: str,
    uploaded_image_name: str,
) -> dict:
    print("Entered save_claim_history()")
    try:
        from openpyxl import load_workbook
    except ImportError:
        return {
            "saved": False,
            "error": "openpyxl is required to save claim history.",
        }

    try:
        with CLAIM_HISTORY_LOCK:
            workbook = load_workbook(EXCEL_FILE)
            sheet = workbook[CLAIM_HISTORY_SHEET] if CLAIM_HISTORY_SHEET in workbook.sheetnames else None
            if sheet is None:
                sheet = workbook.create_sheet(CLAIM_HISTORY_SHEET)
                sheet.append(CLAIM_HISTORY_HEADERS)
            elif sheet.max_row == 1 and all(sheet.cell(1, column).value is None for column in range(1, len(CLAIM_HISTORY_HEADERS) + 1)):
                for column, header in enumerate(CLAIM_HISTORY_HEADERS, start=1):
                    sheet.cell(1, column).value = header

            claim_id = next_claim_id(sheet.max_row)
            row = claim_history_row(
                claim_id=claim_id,
                result=result,
                requested_user_id=requested_user_id,
                requested_purchase_id=requested_purchase_id,
                uploaded_image_name=uploaded_image_name,
            )
            sheet.append(row)
            workbook.save(EXCEL_FILE)

        return {"saved": True, "claimId": claim_id, "sheet": CLAIM_HISTORY_SHEET}
    except PermissionError:
        return {
            "saved": False,
            "error": "Close Warranty_Claim_Data.xlsx and try again so the app can write claim history.",
        }
    except Exception as exc:
        return {"saved": False, "error": str(exc)}
    print("End of save_claim_history()")


def next_claim_id(current_max_row: int) -> str:
    history_count = max(0, current_max_row - 1)
    return f"CLM{history_count + 1:04d}"


def claim_history_row(
    claim_id: str,
    result: dict,
    requested_user_id: str,
    requested_purchase_id: str,
    uploaded_image_name: str,
) -> list:
    user = result.get("user") or {}
    purchase = result.get("purchase") or {}
    decision = result.get("decision") or {}
    warranty = result.get("warranty") or {}
    ocr = result.get("ocr") or {}
    cnn = result.get("cnn") or {}
    defect = result.get("defect") or {}

    if result.get("error"):
        decision_status = "error"
        decision_title = "Claim check failed"
        decision_reason = str(result.get("error"))
        approved = False
    else:
        decision_status = decision.get("status")
        decision_title = decision.get("title")
        decision_reason = decision.get("message")
        approved = bool(decision.get("approved"))

    return[
        claim_id,
        datetime.now().isoformat(),
        user.get("user_id") or requested_user_id,
        purchase.get("purchase_id") or requested_purchase_id,
        purchase.get("product_id") or "",
        purchase.get("model_name") or "",
        uploaded_image_name,
        decision_status or "",
        approved,
        decision_title or "",
        decision_reason or "",
        warranty.get("daysLeft", ""),
        excel_text(ocr.get("text", "")),
        ocr.get("detectedProductId") or "",
        ocr.get("detectedModelName") or "",
        ocr.get("serialNumber") or "",
        cnn.get("predictedClass") or "",
        cnn.get("confidence", ""),
        defect.get("predictedClass") or defect.get("prediction") or "",
        defect.get("confidence", ""),
    ]


def excel_text(value: Any, limit: int = 32000) -> str:
    text = "" if value is None else str(value)
    return text[:limit]


def read_claim_history(max_records: int = 100) -> dict:
    """Read the ClaimHistory sheet from the Excel workbook and return recent records."""
    try:
        from openpyxl import load_workbook
    except ImportError:
        return {
            "error": "openpyxl is required to read claim history.",
            "history": [],
        }

    try:
        if not EXCEL_FILE.exists():
            return {"history": []}

        workbook = load_workbook(EXCEL_FILE, data_only=True)
        if CLAIM_HISTORY_SHEET not in workbook.sheetnames:
            return {"history": []}

        sheet = workbook[CLAIM_HISTORY_SHEET]
        rows = list(sheet.iter_rows(values_only=True))
        if not rows or len(rows) < 2:
            return {"history": []}

        headers = [
            str(h) if h is not None else f"col{idx}"
            for idx, h in enumerate(rows[0], start=1)
        ]

        data: list[dict] = []

        for row in rows[1:]:
            record: dict = {}

            for header, cell in zip(headers, row):
                # convert dates to ISO string for JSON
                if isinstance(cell, (datetime, date)):
                    record[header] = cell.isoformat()
                    continue

                # normalize legacy checked_at strings like "2026-07-06 10:30:45"
                if header == "checked_at" and isinstance(cell, str):
                    try:
                        dt = datetime.strptime(
                            cell.strip(), "%Y-%m-%d %H:%M:%S"
                        )
                        record[header] = dt.isoformat()
                        continue
                    except Exception:
                        # leave as-is if parsing fails
                        pass

                record[header] = cell

            data.append(record)

        recent = list(reversed(data))[:max_records]
        return {"history": recent}

    except Exception as exc:
        return {"error": str(exc), "history": []}

def main() -> None:
    server = ThreadingHTTPServer(("localhost", 5000), ClaimApiHandler)
    print("Warranty claim app running at http://localhost:5000", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
