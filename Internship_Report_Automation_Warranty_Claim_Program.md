# INTERNSHIP PROJECT REPORT

## AUTOMATION WARRANTY CLAIM PROGRAM

### An OCR, CNN and CSV-Based Product Warranty Verification System

**Submitted by:**  
Name: ______________________________  
Roll Number: _______________________  
Course/Branch: _____________________  
Institute: _________________________  

**Internship Organization:** Escorts Kubota Limited  
**Project Guide:** ______________________________  
**Faculty Guide:** ______________________________  
**Internship Period:** ___________________________  
**Submission Date:** June 2026

---

## CERTIFICATE

This is to certify that **______________________________** has successfully completed the internship project titled **"Automation Warranty Claim Program"** at **Escorts Kubota Limited**. The work presented in this report is a record of the project completed during the internship period under the assigned guidance.

The project demonstrates the design and implementation of a browser-based warranty claim verification system using image upload, Optical Character Recognition (OCR), Convolutional Neural Networks (CNN), structured CSV records and rule-based claim decision logic.

Project Guide Signature: ____________________  
Faculty Guide Signature: ____________________  
Date: ____________________

---

## DECLARATION

I declare that this report titled **"Automation Warranty Claim Program"** is based on the work carried out by me during my internship. The implementation, observations and results included in this report are presented for academic purposes. Wherever external libraries and frameworks have been used, they have been acknowledged.

Student Signature: ____________________  
Name: _______________________________  
Date: ________________________________

---

## ACKNOWLEDGEMENT

I express my sincere gratitude to Escorts Kubota Limited for providing the opportunity to work on this internship project. I thank my project guide, faculty guide and all team members who provided technical direction and feedback during development.

This project helped me gain practical experience in Python backend development, web application development, image preprocessing, OCR, convolutional neural networks, dataset preparation, API design, validation testing and technical problem solving.

---

## ABSTRACT

The Automation Warranty Claim Program is a prototype web application developed to assist in the verification of product warranty claims. A user uploads a product image and enters a user ID and purchase ID. The system then combines customer record lookup, purchase ownership verification, warranty-date calculation, OCR-based label reading, product-model image classification and visible-defect classification.

The frontend is implemented using HTML, CSS and JavaScript. The backend is implemented in Python and exposes a multipart HTTP API. Customer, product and purchase information is stored in CSV files. OCR is attempted through EasyOCR, with Tesseract as a fallback. Two TensorFlow/Keras models are used: a 15-class Sony television model classifier and a binary defect classifier.

Measured validation showed **27.27% top-1 accuracy and 52.27% top-3 accuracy** for the current 15-class product model on 44 validation images. The binary defect model achieved **95.40% accuracy** on 87 validation images. The product-model result indicates that the current model should be treated as an experimental supporting signal rather than a final identity decision. The defect model is considerably stronger on its current validation set, although broader real-world testing is still required.

The system successfully performs deterministic user, purchase and warranty lookup. In the tested case, user `U039` and purchase `P011` were correctly linked to customer Priya38 and product Sony A80L (`SONY001`), with warranty valid through June 30, 2026.

**Keywords:** Warranty automation, OCR, CNN, TensorFlow, image classification, defect detection, Python, JavaScript, CSV, REST-style API.

---

## TABLE OF CONTENTS

1. Introduction  
2. Organization and Project Context  
3. Problem Statement  
4. Objectives  
5. Scope and Limitations  
6. Requirement Analysis  
7. System Architecture  
8. Technology Stack  
9. Dataset and Data Preparation  
10. System Design and Algorithms  
11. Module-Wise Code Explanation  
12. User Interface and API Operation  
13. Testing and Measured Results  
14. Accuracy Analysis  
15. Security, Reliability and Error Handling  
16. Challenges and Solutions  
17. Future Enhancements  
18. Conclusion  
19. References  
20. Appendices

---

# 1. INTRODUCTION

Warranty claim processing normally requires customer identification, purchase verification, warranty-date checking and inspection of product evidence. When these steps are performed manually, the process can be slow and inconsistent. Images may be unclear, IDs may be entered incorrectly and product records may be distributed across different files.

The Automation Warranty Claim Program was developed as a proof of concept for combining these operations into one workflow. The application accepts:

- An uploaded product image.
- A customer user ID.
- A purchase ID.

It returns:

- Customer details.
- Product and purchase details.
- Warranty status.
- OCR reading.
- Predicted product model and confidence.
- Predicted defect status and confidence.
- A final rule-based claim decision.

The application is designed as a decision-support prototype. It does not automatically authorize financial settlement or replacement.

# 2. ORGANIZATION AND PROJECT CONTEXT

The project interface is branded for Escorts Kubota Limited and demonstrates how warranty operations can be digitized. The image datasets currently available in the project are Sony television datasets. Therefore, the present implementation should be understood as a technical prototype of the workflow. For production use at Escorts Kubota, the Sony-specific products, keywords, models and images must be replaced with approved Escorts Kubota product and defect data.

This distinction is important:

- The workflow and software architecture are reusable.
- The current trained image models are domain-specific to the available Sony television data.
- Production deployment requires organization-specific datasets, validation and business approval.

# 3. PROBLEM STATEMENT

The project addresses the following problems:

1. Manual searching of customer and purchase records.
2. Manual calculation of whether a warranty is active.
3. Difficulty reading model or serial information from uploaded images.
4. Need to identify whether an image belongs to the expected product.
5. Need to detect visible product damage.
6. Lack of a single screen showing all verification results.
7. Risk of accepting a claim for a purchase that does not belong to the entered user.

# 4. OBJECTIVES

The primary objectives were:

- Build an easy-to-use web interface for warranty verification.
- Validate user and purchase ownership from structured records.
- Read product information from images using OCR.
- Classify product models using a CNN.
- Classify an uploaded image as defective or good.
- Calculate warranty status from the stored warranty end date.
- Provide understandable approval or rejection messages.
- Prevent false results when the backend is unavailable.
- Display loading and error states during long model processing.
- Measure the actual validation accuracy of the trained models.

# 5. SCOPE AND LIMITATIONS

## 5.1 Scope

The implemented prototype supports:

- Image upload in common browser-supported image formats.
- Case-insensitive user ID and purchase ID matching.
- Ownership validation between user and purchase.
- CSV-based customer, product and purchase lookup.
- OCR preprocessing and text extraction.
- Brand keyword detection.
- Product ID, model and serial-number extraction.
- CNN-based model prediction.
- CNN-based defect prediction.
- Warranty-date calculation.
- Browser-based claim result, OCR result, warranty record and session history views.

## 5.2 Limitations

- The product dataset contains only 15 Sony television classes.
- The product model has low measured top-1 validation accuracy.
- OCR depends strongly on image clarity, label visibility and OCR engine availability.
- EasyOCR/PyTorch could not start during the measured local test.
- Tesseract did not detect text in the test image.
- CSV storage is suitable for a prototype but not a multi-user production system.
- Claim history is stored only in browser memory and is lost after refresh.
- Models are loaded during prediction, causing a first-request delay of approximately 45 to 60 seconds on the test machine.
- There is no login, role-based access control or persistent audit database.
- Validation datasets are relatively small and may not represent field conditions.

# 6. REQUIREMENT ANALYSIS

## 6.1 Functional Requirements

| ID | Requirement |
|---|---|
| FR-01 | The user shall upload a product image. |
| FR-02 | The user shall enter a user ID. |
| FR-03 | The user shall enter a purchase ID. |
| FR-04 | The system shall verify that the user exists. |
| FR-05 | The system shall verify that the purchase exists. |
| FR-06 | The system shall verify that the purchase belongs to the user. |
| FR-07 | The system shall load associated product details. |
| FR-08 | The system shall calculate whether the warranty is active. |
| FR-09 | The system shall attempt OCR on the uploaded image. |
| FR-10 | The system shall classify the product image. |
| FR-11 | The system shall classify visible defect status when appropriate. |
| FR-12 | The system shall display all results and a final decision. |
| FR-13 | The system shall display meaningful errors. |

## 6.2 Non-Functional Requirements

- **Usability:** The workflow should require only an image and two IDs.
- **Maintainability:** Data files, model files and backend modules are separated.
- **Portability:** The application runs using Python and a standard web browser.
- **Traceability:** The output shows OCR text, model prediction and confidence.
- **Safety:** A failed API or model must not silently create a positive match.
- **Performance:** The UI must show a processing state during long inference.

# 7. SYSTEM ARCHITECTURE

The application follows a browser-client and Python-server architecture.

```text
Browser UI
   |
   | Multipart POST: user_id, purchase_id, image
   v
Python HTTP API (/api/check-claim)
   |
   +--> CSV user/purchase/product lookup
   +--> OCR image preprocessing and text reading
   +--> Brand keyword rules
   +--> Product CNN prediction
   +--> Defect CNN prediction
   +--> Warranty calculation
   +--> Rule-based decision engine
   |
   v
JSON response
   |
   v
Customer, product, OCR, CNN, defect and decision display
```

## 7.1 Request Flow

1. The browser validates that an image, user ID and purchase ID are present.
2. The button changes to a processing state and duplicate clicks are disabled.
3. JavaScript constructs a `FormData` request.
4. The backend parses the multipart request.
5. The image is written to a temporary file.
6. CSV records are loaded.
7. User and purchase records are validated.
8. OCR and CNN processing is performed.
9. Warranty days remaining are calculated.
10. The decision engine creates the claim status.
11. The backend returns JSON.
12. The frontend renders the result and adds it to session history.

# 8. TECHNOLOGY STACK

## 8.1 Software

| Component | Technology |
|---|---|
| Frontend | HTML5, CSS3, JavaScript |
| Backend | Python 3.11.2 |
| HTTP Server | `http.server.ThreadingHTTPServer` |
| Data Handling | pandas 2.0.3 |
| Numerical Processing | NumPy 1.26.4 |
| Deep Learning | TensorFlow 2.17.0 / Keras |
| Image Processing | Pillow 11.2.1, OpenCV when available |
| OCR | EasyOCR, Tesseract fallback |
| Text Matching | Regular expressions, fuzzy keyword matching |
| Similarity Matching | scikit-learn 1.5.1, TF-IDF and cosine similarity |
| Storage | CSV files and Keras model files |

## 8.2 Hardware Used for Validation

The validation was executed locally on a Windows computer using CPU inference. TensorFlow reported CPU optimization support. No GPU was used by the application during the recorded evaluation.

# 9. DATASET AND DATA PREPARATION

## 9.1 Product Image Dataset

The original TV dataset contains 231 images across 15 product classes. Cleaning and duplicate removal reduced the deduplicated set to 199 images. Augmentation expanded the training data while keeping validation images unchanged.

| Dataset Stage | Images | Classes |
|---|---:|---:|
| Original `TV_datasets` | 231 | 15 |
| Cleaned dataset | 231 | 15 |
| Cleaned and deduplicated | 199 | 15 |
| Augmented dataset | 974 | 15 |
| Augmented training split | 930 | 15 |
| Unchanged validation split | 44 | 15 |

Product classes:

`A1E`, `A80J`, `A80K`, `A8F`, `A8G`, `A8H`, `A90J`, `A90K`, `A95K`, `A95L`, `BRAVIA 2`, `BRAVIA 3`, `BRAVIA 7`, `BRAVIA 9`, `S20B`.

## 9.2 Product Training Distribution

| Class | Training Images | Validation Images |
|---|---:|---:|
| A1E | 72 | 3 |
| A80J | 72 | 3 |
| A80K | 42 | 2 |
| A8F | 72 | 3 |
| A8G | 42 | 2 |
| A8H | 48 | 2 |
| A90J | 78 | 4 |
| A90K | 66 | 3 |
| A95K | 96 | 4 |
| A95L | 78 | 4 |
| BRAVIA 2 | 60 | 3 |
| BRAVIA 3 | 48 | 3 |
| BRAVIA 7 | 60 | 3 |
| BRAVIA 9 | 66 | 3 |
| S20B | 30 | 2 |
| **Total** | **930** | **44** |

## 9.3 Defect Dataset

| Dataset Stage | Images | Classes |
|---|---:|---:|
| Original defect dataset | 455 | 2 |
| Cleaned defect dataset | 435 | 2 |
| Training split | 348 | 2 |
| Validation split | 87 | 2 |

| Class | Training Images | Validation Images |
|---|---:|---:|
| Defective | 220 | 55 |
| Good | 128 | 32 |
| **Total** | **348** | **87** |

## 9.4 Structured CSV Data

| File | Rows | Main Columns |
|---|---:|---|
| `users_large.csv` | 50 | user_id, name, email, phone |
| `products_large.csv` | 47 | product_id, model_name, brand, category, launch_year, warranty_years |
| `purchases_large.csv` | 80 | purchase_id, user_id, product_id, model_name, purchase_date, warranty_end |

## 9.5 Cleaning Process

The cleaning code:

- Verifies that each file is a valid image.
- Converts images to RGB.
- Resizes images to 224 x 224 pixels.
- Saves a normalized JPEG copy.
- Uses SHA-256 hashes to detect duplicate files.
- Uses a random seed of 42.
- Creates training and validation folders.
- Produces a CSV manifest.

## 9.6 Augmentation Process

Five variants are generated for each training image. Validation images are copied unchanged. Transformations include:

- Horizontal mirroring with 65% probability.
- Rotation between -8 and +8 degrees.
- Random crop and resize.
- Brightness variation from 0.85 to 1.15.
- Contrast variation from 0.85 to 1.20.
- Color variation from 0.85 to 1.15.

Keeping validation images unchanged is necessary for a more meaningful evaluation.

# 10. SYSTEM DESIGN AND ALGORITHMS

## 10.1 User and Purchase Verification

The system normalizes entered IDs and performs case-insensitive matching. The decision sequence is:

```text
IF user does not exist:
    return "No user record exists"
ELSE IF purchase does not exist:
    return "No purchase or warranty record exists"
ELSE IF purchase.user_id != entered user_id:
    return "Purchase does not belong to user"
ELSE:
    continue with image and warranty checks
```

## 10.2 Warranty Calculation

The backend parses `warranty_end` as a date.

```text
days_left = warranty_end - current_date
warranty_active = days_left >= 0
```

For `P011`, the warranty end date is June 30, 2026. On June 15, 2026, the calculation produced 15 days remaining.

## 10.3 OCR Pipeline

OCR preprocessing generates multiple image candidates:

- Original or resized image.
- Grayscale contrast-enhanced image.
- Clockwise rotation.
- Counter-clockwise rotation.
- Contrast-enhanced rotations.
- Sharpened image.
- Thresholded image.

EasyOCR is attempted first. If it cannot be imported or initialized, Tesseract is attempted. If neither engine returns text, the backend continues with an empty OCR result and does not invent text.

## 10.4 Keyword Detection

Sony/company keywords include `sony`, `bravia` and known model names. Other-brand keywords include Samsung, LG, Xiaomi, OnePlus, TCL, Hisense, Panasonic, Philips, Haier, Toshiba, Sharp and others.

Matching uses:

- Normalized exact phrase matching.
- Approximate token matching using `SequenceMatcher`.
- A similarity ratio of at least 0.75 for selected short keywords.

## 10.5 Product Detail Extraction

Regular expressions and master-data comparison extract:

- Product IDs such as `SONY001`.
- Model names such as `A80L`.
- Serial numbers following labels such as `serial`, `S/N` or `SR NO`.

## 10.6 Product CNN

The product classifier uses transfer learning with MobileNetV2:

```text
Input image: 224 x 224 x 3
Data augmentation layer
MobileNetV2 convolutional base
Global average pooling
Dropout: 0.25
Dense softmax output: 15 classes
```

Training configuration:

- Initial Adam learning rate: 0.0005.
- Loss: sparse categorical cross-entropy.
- Metric: accuracy.
- Default initial epochs: 10.
- Default fine-tuning epochs: 8.
- Fine-tuning learning rate: 0.00001.
- Last 35 MobileNetV2 layers available for fine-tuning.
- Class weights calculated from training distribution.
- Confidence threshold: 60%.

## 10.7 Defect CNN

The defect model uses the same prediction utility with two output labels:

- `defective`
- `good`

The defect is accepted as detected only when:

- Prediction confidence is at least 60%.
- The predicted class is not one of the recognized good/non-defective labels.

## 10.8 Decision Engine

The final decision order is:

1. Reject if another brand is detected.
2. Reject if OCR is unreadable and company identity is not confirmed.
3. Reject if Sony/company identity is not confirmed.
4. Reject if image product details do not match the purchase.
5. Reject if warranty is expired.
6. Reject if the product CNN is unavailable.
7. Reject if product CNN confidence is below threshold.
8. Reject if the defect CNN is unavailable.
9. Reject if defect confidence is below threshold.
10. Reject if no defect is detected.
11. Mark as approved for review when all conditions pass.

The wording **"approved for review"** is appropriate because a production claim should still be audited before settlement.

# 11. MODULE-WISE CODE EXPLANATION

## 11.1 `frontend/index.html`

Defines:

- Sidebar navigation.
- Image upload control.
- User and purchase fields.
- Verification button.
- Customer and product result cards.
- OCR details.
- Warranty records.
- Claim history.

## 11.2 `frontend/styles.css`

Provides:

- Escorts Kubota themed layout.
- Responsive panels.
- Upload preview styling.
- Decision banners.
- Details grid and OCR cards.
- Disabled/loading button state.

## 11.3 `frontend/app.js`

Responsibilities:

- Image preview.
- Input validation.
- Multipart API request.
- Loading state during model processing.
- API endpoint selection for port 5000 or Live Server/file use.
- JSON error handling.
- Rendering customer, product, OCR, CNN and defect fields.
- Session-only claim history.
- HTML escaping to reduce injection risk.

## 11.4 `backend/api_server.py`

This is the main web backend. It:

- Serves frontend and asset files.
- Handles `POST /api/check-claim`.
- Validates multipart fields.
- Creates and removes temporary image files.
- Runs the complete claim pipeline.
- Produces JSON responses.
- Applies the final decision rules.

## 11.5 `backend/product_ocr_checker.py`

This module:

- Imports and initializes OCR engines.
- Preprocesses images.
- Normalizes OCR text.
- Loads keyword rules.
- Detects company and competitor keywords.
- Supports CNN fallback for product confirmation.

## 11.6 `backend/warranty_claim_checker.py`

This module:

- Loads CSV files.
- Normalizes searchable values.
- Finds customers and purchases.
- Extracts product IDs and serial numbers.
- Detects model names from OCR.
- Calculates and prints warranty information for command-line use.

## 11.7 `backend/train_product_cnn.py`

This module supports:

- Dataset inspection.
- MobileNetV2 model training.
- Fine-tuning.
- Class weighting.
- Saving model labels.
- Validation evaluation.
- Top-3 and per-class accuracy.
- Single-image prediction.

## 11.8 `backend/defect_detector.py`

This module:

- Runs defect prediction.
- Handles skipped checks.
- Applies the 60% defect threshold.
- Maps predictions to defective/good decisions.
- Evaluates the defect model.

## 11.9 `backend/clean_tv_dataset.py`

This module validates, resizes, converts, hashes, deduplicates and splits source images.

## 11.10 `backend/augment_tv_dataset.py`

This module generates controlled training variations while preserving the original validation split.

## 11.11 `backend/product_detail_matcher.py`

This utility performs TF-IDF and cosine-similarity matching over CSV or Excel product master data. It can infer useful text columns and return the highest-scoring records.

## 11.12 `backend/train_product_classifier.py`

This is a separate text-classification utility for structured product text. It is not the primary image CNN used by the web API but provides an alternative approach for text-based product classification.

## 11.13 `backend/integrated_product_claim.py`

Provides a command-line integrated workflow for OCR, optional CNN processing and warranty lookup.

## 11.14 `backend/run_claim_app.py`

Provides a simple interactive command-line entry point for image path and user ID.

# 12. USER INTERFACE AND API OPERATION

## 12.1 Starting the Application

From the project root:

```powershell
python -m backend.api_server
```

Open:

```text
http://localhost:5000
```

## 12.2 API Request

Endpoint:

```text
POST /api/check-claim
```

Multipart fields:

| Field | Description |
|---|---|
| `user_id` | Customer user ID |
| `purchase_id` | Purchase record ID |
| `image` | Uploaded image file |

## 12.3 Main JSON Response Sections

- `user`
- `purchase`
- `product`
- `decision`
- `warranty`
- `ocr`
- `cnn`
- `defect`
- `companyProduct`

# 13. TESTING AND MEASURED RESULTS

All results in this chapter were measured on June 15, 2026.

## 13.1 Syntax and Import Testing

The following checks passed:

- JavaScript syntax check using Node.js.
- Python compilation of the API, OCR, warranty, CNN and defect modules.
- Import of backend paths and default CSV/model locations.
- HTTP server startup.
- Static frontend delivery.
- Multipart API upload.
- JSON response parsing.

## 13.2 End-to-End Test Input

| Input | Value |
|---|---|
| User ID | `U039` |
| Purchase ID | `P011` |
| Test image | `backend/test_images/sony_damage1.jpg` |
| Test image size | 12,976 bytes |

## 13.3 CSV Reading

The system returned:

| Field | Reading |
|---|---|
| User ID | U039 |
| Customer | Priya38 |
| Email | priya38@mail.com |
| Phone | 9000000038 |
| Purchase ID | P011 |
| Product ID | SONY001 |
| Expected model | A80L |
| Brand | Sony |
| Category | OLED |
| Purchase date | July 1, 2023 |
| Warranty end | June 30, 2026 |
| Warranty state | Active |
| Days remaining on June 15, 2026 | 15 |

## 13.4 OCR Reading

During the local test:

| OCR Field | Reading |
|---|---|
| EasyOCR | Could not start on the test machine |
| Tesseract fallback | No text detected |
| Returned OCR text | `[no text detected]` |
| Detected product ID | None |
| Detected model | None |
| Serial number | None |
| Sony keyword matches | None |

This is a valid negative OCR result. The application correctly reports the absence of readable text instead of fabricating a label.

## 13.5 Product CNN Reading

| Rank | Predicted Class | Confidence |
|---:|---|---:|
| 1 | BRAVIA 9 | 64.08% |
| 2 | A1E | 13.32% |
| 3 | A95L | 9.06% |

The top confidence exceeded the 60% threshold, but the predicted model did not match the purchase record's expected A80L model. The current 15-class label file does not contain A80L, which is also a master-data/model-class coverage issue.

## 13.6 Defect CNN Reading

| Rank | Predicted Class | Confidence |
|---:|---|---:|
| 1 | Defective | 78.15% |
| 2 | Good | 21.85% |

The defect CNN classified the test image as defective and exceeded the 60% threshold.

## 13.7 Final Test Decision

```text
Title: Not your product
Reason: Uploaded image could not be identified as A80L / SONY001.
```

The user, purchase and warranty details were still displayed. This is useful because an image mismatch should not hide the valid customer record.

# 14. ACCURACY ANALYSIS

## 14.1 Product Model Validation

Command used:

```powershell
python -m backend.train_product_cnn evaluate `
  --model models\sony_tv_model_cnn_augmented.keras `
  --data-dir TV_datasets_augmented `
  --batch-size 16
```

Measured result:

| Metric | Result |
|---|---:|
| Validation images | 44 |
| Classes | 15 |
| Loss | 2.9686 |
| Top-1 accuracy | 27.27% |
| Top-3 accuracy | 52.27% |

Per-class product accuracy:

| Class | Accuracy | Correct/Total |
|---|---:|---:|
| A1E | 66.67% | 2/3 |
| A80J | 66.67% | 2/3 |
| A80K | 0.00% | 0/2 |
| A8F | 0.00% | 0/3 |
| A8G | 0.00% | 0/2 |
| A8H | 50.00% | 1/2 |
| A90J | 0.00% | 0/4 |
| A90K | 0.00% | 0/3 |
| A95K | 50.00% | 2/4 |
| A95L | 25.00% | 1/4 |
| BRAVIA 2 | 0.00% | 0/3 |
| BRAVIA 3 | 33.33% | 1/3 |
| BRAVIA 7 | 66.67% | 2/3 |
| BRAVIA 9 | 33.33% | 1/3 |
| S20B | 0.00% | 0/2 |

### Interpretation

The product model is not sufficiently accurate for independent claim approval. Likely reasons include:

- Very small validation samples per class.
- High visual similarity between television models.
- Product classes based on general product photographs rather than standardized label images.
- Limited original data before augmentation.
- Class imbalance.
- Domain mismatch between test images and training images.
- Missing A80L class even though A80L exists in the product master record.

The 64.08% confidence in the end-to-end test is not the model's accuracy. Confidence is the softmax score for one image. Validation accuracy measures performance over a labeled dataset.

## 14.2 Defect Model Validation

Command used:

```powershell
python -m backend.train_product_cnn evaluate `
  --model models\defect_model.keras `
  --data-dir defective_image_dataset_cleaned `
  --batch-size 16
```

Measured result:

| Metric | Result |
|---|---:|
| Validation images | 87 |
| Classes | 2 |
| Loss | 0.1960 |
| Accuracy | 95.40% |
| Top-3 accuracy | 100.00% |

Per-class defect accuracy:

| Class | Accuracy | Correct/Total |
|---|---:|---:|
| Defective | 92.73% | 51/55 |
| Good | 100.00% | 32/32 |

For a two-class model, top-3 accuracy is not informative because all classes fit within the top three. The main useful metrics are overall and per-class accuracy.

Approximate confusion counts from the per-class result:

| Actual Class | Correct | Incorrect |
|---|---:|---:|
| Defective | 51 | 4 |
| Good | 32 | 0 |

### Interpretation

The defect model performed strongly on the current validation set. However, production confidence requires:

- A larger independent test dataset.
- Images from actual claim conditions.
- Coverage of different cameras, lighting and backgrounds.
- Defect-type labels such as crack, dent, burn, leakage or missing part.
- Precision, recall, F1-score and confusion-matrix reporting.
- Checks for duplicate or near-duplicate leakage between training and validation.

## 14.3 Deterministic Record Accuracy

CSV ID lookup is deterministic rather than probabilistic. If the records are correct and uniquely keyed, exact normalized matching returns the corresponding record. The test confirmed:

- `U039` exists.
- `P011` exists.
- `P011` belongs to `U039`.
- `P011` maps to `SONY001` and A80L.
- Warranty-date calculation is correct for June 15, 2026.

# 15. SECURITY, RELIABILITY AND ERROR HANDLING

Implemented safeguards include:

- Required-field checks in browser and backend.
- Case-insensitive ID normalization.
- Purchase ownership verification.
- Empty-upload detection.
- Temporary-file deletion after processing.
- Restricted static-file roots.
- HTML escaping before dynamic rendering.
- JSON error responses.
- No false CSV fallback when the backend is unavailable.
- Loading state and disabled button during processing.
- Clear API connection and invalid-response messages.

Recommended production safeguards:

- Authentication and authorization.
- HTTPS.
- File-size limits.
- Image signature/MIME verification.
- Malware scanning.
- Request rate limiting.
- Database constraints and transactions.
- Immutable audit logs.
- Privacy controls for customer data.
- Model-version recording.
- Human review and override logging.

# 16. CHALLENGES AND SOLUTIONS

## 16.1 OCR Engine Availability

**Challenge:** EasyOCR/PyTorch could not initialize locally.  
**Solution:** A Tesseract fallback and safe empty-text response were implemented.

## 16.2 Long First Request

**Challenge:** OCR and two Keras models may take 45 to 60 seconds to initialize and run on CPU.  
**Solution:** The interface immediately displays processing status and disables duplicate clicks.

## 16.3 Wrong API Origin

**Challenge:** Opening the frontend through a file or Live Server caused `/api/check-claim` to target the wrong server.  
**Solution:** JavaScript now uses `http://localhost:5000/api/check-claim` when the page is not served from port 5000.

## 16.4 Product/Image Mismatch

**Challenge:** A valid user and purchase could be associated with an unrelated image.  
**Solution:** Ownership verification and image-product verification are separate. Customer details can be shown while the claim remains rejected.

## 16.5 Small Product Dataset

**Challenge:** The product model performs poorly across 15 visually similar classes.  
**Solution:** Cleaning, deduplication, augmentation, transfer learning, class weighting and top-3 reporting were implemented. More original data is still required.

# 17. FUTURE ENHANCEMENTS

1. Replace Sony data with approved Escorts Kubota product and component datasets.
2. Include every model that exists in the product master, including A80L in the current prototype.
3. Collect standardized nameplate and serial-label images.
4. Train a dedicated object detector to locate labels and damaged regions.
5. Add OCR confidence and bounding boxes.
6. Keep TensorFlow models loaded in memory for faster requests.
7. Add asynchronous job processing and progress updates.
8. Store claims in PostgreSQL or another production database.
9. Add login, roles and audit trails.
10. Add claim document upload and invoice OCR.
11. Add confusion matrices, precision, recall and F1-score.
12. Use an independent test set that was never used during development.
13. Add model drift monitoring and periodic retraining.
14. Add manual reviewer feedback to improve future models.
15. Package the application using Docker and a production WSGI/ASGI server.

# 18. CONCLUSION

The Automation Warranty Claim Program successfully integrates web-based data entry, CSV record verification, warranty calculation, OCR, product classification and defect detection into one workflow. The deterministic portion of the application correctly linked `U039` and `P011`, returned the expected customer and A80L product record and calculated an active warranty with 15 days remaining on June 15, 2026.

The defect classifier achieved a measured validation accuracy of 95.40%, showing promising performance on the available two-class dataset. The product classifier achieved only 27.27% top-1 accuracy and must be improved before it can be trusted for automatic product identification. The end-to-end test also demonstrated that a high single-image confidence does not guarantee a correct model prediction.

The project is therefore a functional and useful prototype, especially for record lookup, workflow integration and defect-screening research. Production use requires organization-specific data, stronger product-model training, broader validation, persistent storage, security controls and human review.

# 19. REFERENCES

1. Python Software Foundation, Python 3 Documentation.  
2. TensorFlow and Keras Documentation.  
3. MobileNetV2: Sandler et al., "MobileNetV2: Inverted Residuals and Linear Bottlenecks."  
4. pandas Documentation.  
5. scikit-learn Documentation.  
6. EasyOCR Documentation.  
7. Tesseract OCR Documentation.  
8. Pillow Documentation.  
9. MDN Web Docs for HTML, CSS, JavaScript, Fetch API and FormData.  
10. Project source code and measured local validation output, June 15, 2026.

# 20. APPENDICES

## Appendix A: Project Folder Structure

```text
automation warrenty claim program/
|-- assets/
|-- backend/
|   |-- api_server.py
|   |-- augment_image_folder.py
|   |-- augment_tv_dataset.py
|   |-- clean_tv_dataset.py
|   |-- defect_detector.py
|   |-- integrated_product_claim.py
|   |-- product_detail_matcher.py
|   |-- product_ocr_checker.py
|   |-- run_claim_app.py
|   |-- train_product_classifier.py
|   |-- train_product_cnn.py
|   `-- warranty_claim_checker.py
|-- csv/
|   |-- products_large.csv
|   |-- purchases_large.csv
|   `-- users_large.csv
|-- frontend/
|   |-- app.js
|   |-- index.html
|   `-- styles.css
|-- models/
|   |-- defect_model.keras
|   |-- defect_model.labels.txt
|   |-- sony_tv_model_cnn_augmented.keras
|   `-- sony_tv_model_cnn_augmented.labels.txt
|-- TV_datasets_augmented/
`-- defective_image_dataset_cleaned/
```

## Appendix B: Important Commands

Start application:

```powershell
python -m backend.api_server
```

Evaluate product model:

```powershell
python -m backend.train_product_cnn evaluate `
  --model models\sony_tv_model_cnn_augmented.keras `
  --data-dir TV_datasets_augmented
```

Evaluate defect model:

```powershell
python -m backend.train_product_cnn evaluate `
  --model models\defect_model.keras `
  --data-dir defective_image_dataset_cleaned
```

Inspect product dataset:

```powershell
python -m backend.train_product_cnn inspect --data-dir TV_datasets_augmented
```

## Appendix C: Sample API Result Summary

```json
{
  "user": {
    "user_id": "U039",
    "name": "Priya38"
  },
  "purchase": {
    "purchase_id": "P011",
    "product_id": "SONY001",
    "model_name": "A80L",
    "warranty_end": "2026-06-30"
  },
  "warranty": {
    "active": true,
    "daysLeft": 15
  },
  "ocr": {
    "text": "[no text detected]"
  },
  "cnn": {
    "predictedClass": "BRAVIA 9",
    "confidence": 0.640840888
  },
  "defect": {
    "predictedClass": "defective",
    "confidence": 0.781487226
  },
  "decision": {
    "title": "Not your product",
    "approved": false
  }
}
```

## Appendix D: Suggested Screenshots for Final Submission

Insert the following screenshots when preparing the final printed copy:

1. Claim Intake page before submission.
2. Uploaded image preview with `U039` and `P011`.
3. Processing state.
4. Customer and warranty details.
5. OCR and CNN result card.
6. Warranty Records page.
7. Claim History page.
8. Product model evaluation terminal output.
9. Defect model evaluation terminal output.

---

**End of Report**
