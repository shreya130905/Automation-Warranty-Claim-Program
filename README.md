# Automation Warranty Claim Program

An internship prototype for automating product warranty claim verification using customer records, OCR, CNN image classification, and rule-based decision logic.

The system accepts a customer `user_id`, a `purchase_id`, and a product image. It checks whether the purchase belongs to the user, whether the warranty is active, whether the image appears to show the expected company product, and whether a visible defect is detected.

## Features

- Browser-based warranty claim form
- Excel-based customer, product, and purchase lookup
- OCR-based product label reading
- Brand keyword detection
- Product-model CNN prediction
- Defect CNN prediction
- Rule-based final claim decision
- Claim history tracking in Excel
- Claim result display with OCR, CNN, warranty, and customer details

## Project Workflow

```text
User enters user ID + purchase ID + uploads product image
        |
Frontend sends request to backend API
        |
Backend checks users, purchases, and products from Excel sheets
        |
Backend runs OCR on the uploaded image
        |
Backend checks brand/model/product details
        |
Backend runs product CNN
        |
Backend runs defect CNN if previous checks pass
        |
Backend saves claim result to Excel ClaimHistory sheet
        |
Backend returns final decision
        |
Frontend displays the result
```

## Project Structure

```text
automation warrenty claim program/
|-- backend/
|   |-- api_server.py                  # Main web API and claim pipeline
|   |-- warranty_claim_checker.py       # Excel lookup and warranty logic
|   |-- product_ocr_checker.py          # OCR and brand keyword detection
|   |-- train_product_cnn.py            # Product CNN training/prediction
|   |-- defect_detector.py              # Defect detection model logic
|   |-- integrated_product_claim.py     # CLI-based integrated claim flow
|   `-- brand_rules/
|       |-- sony_keywords.txt
|       `-- other_brand_keywords.txt
|-- frontend/
|   |-- index.html
|   |-- app.js
|   `-- styles.css
|-- excel/
|   `-- Warranty_Claim_Data.xlsx        # Main data source (Users, Products, Purchases, ClaimHistory)
|-- csv/                                # Legacy CSVs (optional, no longer required)
|-- assets/
|-- models/
`-- README.md
```

## Requirements

Main Python libraries used by the project:

```text
pandas
openpyxl
pillow
opencv-python
easyocr
pytesseract
tensorflow
scikit-learn
joblib
```

Install them with:

```powershell
python -m pip install pandas openpyxl pillow opencv-python easyocr pytesseract tensorflow scikit-learn joblib
```

Note: `pytesseract` also needs the Tesseract OCR desktop program installed separately on Windows. EasyOCR can still work without Tesseract.

## Data Source

All warranty claim data is stored in a single Excel file:

**File:** `excel/Warranty_Claim_Data.xlsx`

**Sheets:**
1. **Users** - Customer information (user_id, name, email, phone)
2. **Products** - Product catalog (product_id, model_name, brand, category, launch_year)
3. **Purchases** - Purchase history (purchase_id, user_id, product_id, model_name, purchase_date)
4. **ClaimHistory** - Warranty claim records (claim_id, checked_at, user_id, purchase_id, decision, etc.)

The backend reads Users, Products, and Purchases sheets for validation. All warranty claim results are automatically saved to the ClaimHistory sheet.

## How To Run

Open PowerShell in the project root:

```powershell
cd "C:\Users\Shreya\Downloads\automation warrenty claim program"
```

Run the backend server:

```powershell
python -m backend.api_server
```

Then open this URL in the browser:

```text
http://localhost:5000
```

## Important Files To Understand First

Start with these files in this order:

1. `excel/Warranty_Claim_Data.xlsx` - Main data source (Users, Products, Purchases, ClaimHistory sheets)
2. `backend/warranty_claim_checker.py` - Excel data access and warranty logic
3. `backend/api_server.py` - Web API and claim pipeline orchestration
4. `backend/product_ocr_checker.py` - OCR text extraction and brand detection
5. `backend/train_product_cnn.py` - Product classification model
6. `backend/defect_detector.py` - Defect detection model
7. `frontend/app.js` - Web interface

## Main Backend Logic

The most important function is:

```python
run_claim_pipeline(user_id, purchase_id, image_path)
```

It is located in:

```text
backend/api_server.py
```

This function performs:

- user validation
- purchase validation
- user-purchase ownership check
- OCR text extraction
- product/model matching
- warranty date check
- product CNN check
- defect CNN check
- final claim decision

The final decision is built by:

```python
build_decision(...)
```

## Current Decision Gates

The claim passes through these checks:

```text
1. User exists
2. Purchase exists
3. Purchase belongs to the entered user
4. Uploaded image is readable
5. Company product is detected
6. Product/model matches the warranty record
7. Warranty is active
8. Product CNN is confident
9. Defect CNN detects a defect
```

If any important check fails, the claim is rejected or marked for correction.

## Recommended Enhancements

Good next improvements for this project:

1. Add serial number verification
2. Add an admin dashboard for claim statistics from ClaimHistory
3. Add a step-by-step verification checklist in the UI
4. Validate uploaded image type and file size
5. Improve product CNN accuracy with more training images
6. Replace the built-in HTTP server with FastAPI
7. Add unit tests for warranty and claim decision logic
8. Export ClaimHistory statistics to PDF reports

## Best Enhancement To Start With

Serial number verification is the best first enhancement.

Current product/model matching confirms the product type. Serial number matching would confirm the exact physical product owned by the customer.

Suggested logic:

```text
OCR detects serial number
        |
Compare with purchase record serial number
        |
If serial number matches, product identity is strongly confirmed
        |
If serial number mismatches, reject as suspicious claim
        |
If serial number is missing, fall back to product/model matching
```

## Notes

This is a prototype project. The current datasets and trained models are based on Sony TV images, while the report/project branding refers to Escorts Kubota Limited. For production use, the datasets, keywords, model classes, and defect images should be replaced with organization-specific product data.
