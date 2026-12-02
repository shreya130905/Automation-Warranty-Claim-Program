# Tractor Warranty Claim Verification Prototype

This project is a browser-based prototype for checking tractor warranty claims. It combines:

- a 10-class MobileNetV2 tractor classifier,
- Tesseract/EasyOCR text extraction,
- customer, purchase, product, and warranty records stored in an Excel workbook,
- a rule-based claim decision, and
- claim-history logging in the same workbook.

The active application is configured for Escorts Kubota tractors and their supported series.

## How the web application works

1. The user enters a **User ID**, a **Purchase ID**, and uploads a tractor image.
2. `POST /api/check-claim` validates the uploaded image and looks up:
   - the customer in the `Users` sheet,
   - the purchase in the `Purchases` sheet, and
   - the product in the `Products` sheet.
3. `models/tractor_combined_classifier_finetuned.h5` classifies the image into one of 10 classes.
4. OCR reads text from the image. The result is matched against product IDs and model names from the workbook.
5. The app verifies:
   - whether the classifier considers the image an Escorts product,
   - whether the tractor/model matches the user's purchase record,
   - and whether the warranty end date is today or later.
6. The decision is returned to the browser and appended to the workbook's `ClaimHistory` sheet.

Images are limited to 10 MB. Temporary upload files are removed after each request.

## Claim decisions

The current decision engine returns one of these outcomes:

- **Claim eligible** — the Escorts tractor/classifier, purchase-model match, and active warranty all pass.
- **Not an Escorts product** — the combined classifier predicts `not_escorts`.
- **Brand/series not confirmed** — the combined classifier is not confident enough.
- **Not your product** — the detected/model-CNN result does not match the purchase record.
- **Warranty expired** — the product matches, but the recorded warranty end date has passed.

The brand-confidence threshold is configured as `0.70` in `backend/model_predictor.py`.

### Defect check status

Defect detection is intentionally **not active** for tractors. The API records a skipped tractor defect check and does not use a defect model to approve or reject a claim.

## Tractor classifier

The active web API loads `models/tractor_combined_classifier_finetuned.h5`. The class order is:

```text
farmtrac_atom
farmtrac_champion
farmtrac_prorchard
kubota_l
kubota_mu
kubota_neostar
not_escorts
powertrac_g
powertrac_shaurya
powertrac_steeltrac
```

The order in `COMBINED_CLASSES` must remain synchronized with the model's training class indices.

The repository also contains older tractor checkpoints and scripts:

- `escorts_verifier2.h5` and `tractor_brand_classifier*.h5` belong to an earlier binary/two-model workflow.
- `integrated_tractor_claim.py` demonstrates a separate command-line two-stage workflow.
- The active web API uses only `tractor_combined_classifier_finetuned.h5` and `classify_product()`.

## OCR behavior

OCR is attempted with Tesseract first and EasyOCR as a fallback. The OCR module can create resized, contrast-enhanced, and rotated image candidates before extracting text.

OCR text is used to match:

- product IDs,
- model names, and
- serial-number patterns.

OCR is advisory and may fail on exterior tractor photos or labels with low-quality text. If usable text is not found, the model prediction may still provide a product/model match. OCR should not be treated as proof of ownership or warranty eligibility.

## Excel data

The application uses:

```text
excel/Warranty_Claim_Data.xlsx
```

Required sheets:

| Sheet | Purpose |
| --- | --- |
| `Users` | Customer ID and contact records |
| `Products` | Product catalog, including product ID and model name |
| `Purchases` | Purchase ID, customer, product, purchase date, and warranty end date |
| `ClaimHistory` | API claim decisions and request details |

The API creates `ClaimHistory` if it does not exist. Otherwise, it appends the next claim record to the sheet.

Before running the app:

- back up the workbook,
- keep the required sheet names and column names intact, and
- close the workbook in Excel before submitting a claim, because `openpyxl` needs write access to append history.

The workbook is application data rather than a source-only file. `GET /api/claim-history` returns up to 100 recent saved records, newest first.

## Running the web application

On Windows, double-click `run_app.bat`, or start the server from PowerShell in the project root:

```powershell
python -m backend.api_server
```

When the project's `venv` exists, the module automatically switches to it if `python` points to a different interpreter. This keeps TensorFlow, Pillow, Excel, and OCR packages together. If the project environment is missing, create it and install the dependencies once:

```powershell
py -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

Run the app with the same environment used for installation. Starting it with a different global Python can fail because that interpreter may not have `openpyxl`, Pillow, or the OCR packages installed.

Open the URL printed by the server. It uses port 5000 when available and automatically tries the next local ports if another process is using it. Open the app through this server URL rather than opening `frontend/index.html` directly.

```text
http://127.0.0.1:5000
```

The server is intended to run from the project root because the model loader and project paths are workspace-relative.

For OCR, Tesseract is recommended on Windows. Install the Tesseract executable and make sure `tesseract.exe` is on `PATH`, or install it in the standard `C:\Program Files\Tesseract-OCR\` location. EasyOCR can act as a fallback, but both engines may require additional runtime setup.

## API endpoints

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/` | Serve the claim web page |
| `POST` | `/api/check-claim` | Validate user/purchase records and process an uploaded image |
| `GET` | `/api/claim-history` | Read recent rows from `ClaimHistory` |
| `GET` | `/app.js`, `/styles.css`, `/assets/*` | Serve frontend assets |

A claim submission is a `multipart/form-data` request with `user_id`, `purchase_id`, and `image` fields.

## Frontend pages

The single-page interface provides:

- **Claim Intake** — image preview and claim submission,
- **OCR Verification** — OCR text and matching details,
- **Warranty Records** — customer, purchase, product, and warranty information,
- **Claim History** — recent workbook entries loaded from the API.

## Project layout

```text
backend/
  api_server.py                 Web server and claim decision pipeline
  model_predictor.py            Tractor combined-model loader and classifier
  product_ocr_checker.py        Tesseract/EasyOCR and text utilities
  warranty_claim_checker.py     Excel/record lookup and OCR detail matching
  defect_detector.py            Skipped tractor defect-check response helper
  integrated_tractor_claim.py   Separate tractor command-line workflow

frontend/
  index.html                    Claim application layout
  app.js                        Form submission and result/history rendering
  styles.css                    Interface styles

excel/
  Warranty_Claim_Data.xlsx      Users, products, purchases, and claim history

models/
  tractor_combined_classifier_finetuned.h5
  escorts_verifier2.h5
  tractor_brand_classifier*.h5

tractor_datasets/
  category_classification/
  escorts_verification/
  spare_part_type/
  tractor_brand_model/

assets/
  Escorts/Kubota brand images used by the interface
```

## Limitations

- The app performs eligibility screening, not a confirmed physical warranty approval.
- Tractor defect classification is skipped.
- A classifier probability is not a calibrated claim score.
- OCR accuracy varies by tractor image quality and label placement.
- The current decision is based on the configured workbook records and the active model checkpoint.
- Older datasets and checkpoints do not represent a complete reproducible tractor training history unless their original Colab notebook and run logs are preserved separately.
