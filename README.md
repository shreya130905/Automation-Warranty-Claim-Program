# Tractor Warranty Claim Verification Prototype

A prototype for checking tractor warranty claims using customer and purchase records, image classification, OCR, warranty rules, and an Excel claim log. The current claim application is configured for Escorts Kubota tractor images; earlier Sony TV experiments remain in the repository as legacy work.

## What the prototype does

1. The browser form accepts a customer ID, purchase ID, and tractor image.
2. The backend looks up the customer, purchase, and product in the Excel workbook and checks ownership.
3. A trained image classifier predicts whether the image belongs to the supported tractor classes or the `not_escorts` class.
4. OCR attempts to read product/model/serial information and compare it with the purchase record.
5. Warranty dates and available image matches feed a rule-based claim result.
6. The request and decision details are appended to the workbook's `ClaimHistory` sheet and can be viewed in the app.

This is a demonstration prototype. Tractor defect detection is not yet implemented in the active claim flow: the defect check is explicitly skipped because a tractor defect model has not been trained. A claim result therefore does not establish that a physical defect exists.

## Tractor image classes and models

The active API loads `models/tractor_combined_classifier_finetuned.h5`, a single classifier for all 10 classes. Its output indices, in order, are `farmtrac_atom`, `farmtrac_champion`, `farmtrac_prorchard`, `kubota_l`, `kubota_mu`, `kubota_neostar`, `not_escorts`, `powertrac_g`, `powertrac_shaurya`, and `powertrac_steeltrac`. The index order in `backend/model_predictor.py` must match the class indices used when training. A `not_escorts` prediction is shown as **Not an Escorts product**.

The tractor checkpoints were trained in Google Colab using MobileNetV2 transfer learning. The Colab workflow shown for Escorts verification used a binary `escorts` / `not_escorts` split (1,536 training images and 65 validation images in the displayed run), ImageNet weights, balanced class weights, early stopping, and a fine-tuning stage. A separate brand/series run used 10 classes (1,224 training images and 56 validation images in the displayed run), MobileNetV2, early stopping, and fine-tuning. These counts are the runs shown in the supplied Colab screenshots; they can differ from the current local folders.

The repository includes saved checkpoints from these iterations (`escorts_verifier2.h5`, `tractor_brand_classifier*.h5`, and `tractor_combined_classifier_finetuned.h5`). The active API uses the combined classifier; the separate verifier checkpoint belongs to the older two-stage flow. Keep the Colab notebook or screenshots with the project as training provenance, since the original notebook and full training history are not currently included in this repository. Validation accuracy should be quoted from the corresponding complete run output, and not inferred from the training accuracy or checkpoint filename.

## Excel data and claim history

The application reads `excel/Warranty_Claim_Data.xlsx`:

- `Users`: customer records
- `Products`: product catalog
- `Purchases`: purchase and warranty records
- `ClaimHistory`: claim submissions and decision details, appended by the API

The workbook is application data. Back it up before changing its sheets or columns. The API writes each processed request to `ClaimHistory` and exposes saved records through `/api/claim-history`.

## Project layout

```text
backend/
  api_server.py                 Browser API, claim pipeline, Excel history
  model_predictor.py            Tractor image model loading and prediction
  integrated_tractor_claim.py   Command-line tractor claim workflow
  warranty_claim_checker.py     Excel lookups, warranty and OCR matching
  product_ocr_checker.py        OCR helpers (also contains legacy Sony utilities)
  train_product_cnn.py          Legacy Sony TV CNN training/evaluation utility
frontend/                       Claim form and history UI
excel/Warranty_Claim_Data.xlsx  Customer, product, purchase, and claim records
tractor_datasets/               Tractor image data and train/validation splits
models/                         Tractor and legacy TV model checkpoints
TV_datasets*/                   Legacy Sony TV datasets (ignored by Git)
```

`tractor_datasets/tractor_brand_model/` has `raw`, `train`, and `val` folders. Other tractor dataset folders hold additional experiments such as brand verification and category/spare-part classification. Check each dataset's class folders and split before using it; the currently wired claim API uses the combined classifier described above.

## Run the web application

From the project root, install the Python packages used by the application (including TensorFlow, pandas, openpyxl, Pillow, OpenCV, and the OCR dependency configured in `backend/product_ocr_checker.py`), then run:

```powershell
python -m backend.api_server
```

Open `http://localhost:5000` in a browser. The active model loader expects `models/tractor_combined_classifier_finetuned.h5` and a valid Excel workbook under `excel/`. The API imports the classifier in both package and direct-script launch modes.

## Dataset and model workflow

The tractor data is kept separately under `tractor_datasets/`, with raw, train, and validation folders in the brand/series dataset. The Colab notebook was used for tractor model training; the local `backend/augment_tv_dataset.py` and `backend/train_product_cnn.py` utilities are Sony TV-specific and are not the tractor training pipeline. Preserve the held-out validation split and avoid putting augmented copies of a source image across both training and validation sets. Keep the notebook, screenshots, and full run outputs with the project so the training and evaluation steps can be reproduced and presented.

For a defensible demonstration, show the data folder/classes, explain the split and augmentation method you actually used, demonstrate one prediction, and report validation metrics from the model's own held-out tractor validation data. Do not use augmented training-set accuracy as validation accuracy.

## Legacy TV files

`TV_datasets/`, `TV_datasets_cleaned/`, `TV_datasets_cleaned_dedup/`, `TV_datasets_augmented/`, Sony model checkpoints, and Sony-specific scripts are older project material. They are not used by the active tractor API. They are Git-ignored and can stay on your machine for reference; deleting them is optional and would only reclaim local disk space. Keep them until the tractor demo, workbook, and model files are safely backed up and the active app has been checked without them.

## Known limitations

- Tractor defect detection is skipped in the current API.
- OCR may not read exterior tractor images reliably; many tractor photos do not show a readable model or serial label.
- The combined classifier's confidence is not a calibrated warranty decision or proof that a claim is valid.
- The Colab screenshots show training and validation runs, but do not include a complete final evaluation report; use the full notebook output for any final metric you present.
- Some older modules and utilities remain Sony TV-specific and are not part of the active tractor path.
