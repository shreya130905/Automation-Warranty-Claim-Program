const fileInput = document.getElementById("claimImage");
const previewImage = document.getElementById("previewImage");
const uploadEmpty = document.getElementById("uploadEmpty");
const uploadZone = document.getElementById("uploadZone");
const fileChip = document.getElementById("fileChip");
const fileChipName = document.getElementById("fileChipName");
const clearFileBtn = document.getElementById("clearFile");

const checkClaim = document.getElementById("checkClaim");
const btnLabel = checkClaim.querySelector(".btn-label");
const btnSpinner = checkClaim.querySelector(".btn-spinner");

const userId = document.getElementById("userId");
const purchaseId = document.getElementById("purchaseId");
const userIdGroup = document.getElementById("userIdGroup");
const purchaseIdGroup = document.getElementById("purchaseIdGroup");

const resultState = document.getElementById("resultState");
const resultLoading = document.getElementById("resultLoading");
const resultDetails = document.getElementById("resultDetails");

const resultThumb = document.getElementById("resultThumb");
const resultFileName = document.getElementById("resultFileName");

const decisionBanner = document.getElementById("decisionBanner");
const bannerIcon = document.getElementById("bannerIcon");
const bannerLabel = document.getElementById("bannerLabel");
const bannerMessage = document.getElementById("bannerMessage");

const resultUser = document.getElementById("resultUser");
const customerName = document.getElementById("customerName");
const customerEmail = document.getElementById("customerEmail");
const customerPhone = document.getElementById("customerPhone");
const productId = document.getElementById("productId");
const modelName = document.getElementById("modelName");
const category = document.getElementById("category");
const purchaseDate = document.getElementById("purchaseDate");
const warrantyEnd = document.getElementById("warrantyEnd");
const warrantyPeriod = document.getElementById("warrantyPeriod");

const confidenceSection = document.getElementById("confidenceSection");
const confidenceList = document.getElementById("confidenceList");

const rawOcrBlock = document.getElementById("rawOcrBlock");
const uploadedImageName = document.getElementById("uploadedImageName");
const imageTypeEl = document.getElementById("imageType");
const imageSizeEl = document.getElementById("imageSize");
const detectedProductId = document.getElementById("detectedProductId");
const detectedModel = document.getElementById("detectedModel");
const serialNumber = document.getElementById("serialNumber");
const brandKeywords = document.getElementById("brandKeywords");
const otherKeywords = document.getElementById("otherKeywords");
const companyProductEl = document.getElementById("companyProduct");
const defectCnnEl = document.getElementById("defectCnn");
const ocrRawText = document.getElementById("ocrRawText");

const navItems = document.querySelectorAll(".nav-item");
const pageViews = document.querySelectorAll(".page-view");
const ocrPageState = document.getElementById("ocrPageState");
const warrantyPageState = document.getElementById("warrantyPageState");
const historyPageState = document.getElementById("historyPageState");
const systemStatus = document.getElementById("systemStatus");
const systemStatusText = document.getElementById("systemStatusText");

let latestVerification = null;
const claimHistory = [];

navItems.forEach((item) => {
  item.addEventListener("click", () => showPage(item.dataset.pageTarget));
});

/* ---------------- Upload zone: click, drag & drop, clear ---------------- */

fileInput.addEventListener("change", () => {
  const file = fileInput.files?.[0];
  if (file && !handleFileSelected(file)) fileInput.value = "";
});

["dragover", "dragenter"].forEach((evt) => {
  uploadZone.addEventListener(evt, (e) => {
    e.preventDefault();
    uploadZone.classList.add("drag-over");
  });
});

["dragleave", "dragend"].forEach((evt) => {
  uploadZone.addEventListener(evt, (e) => {
    e.preventDefault();
    uploadZone.classList.remove("drag-over");
  });
});

uploadZone.addEventListener("drop", (e) => {
  e.preventDefault();
  uploadZone.classList.remove("drag-over");
  const file = e.dataTransfer?.files?.[0];
  if (!file) return;
  if (!handleFileSelected(file)) return;
  const dt = new DataTransfer();
  dt.items.add(file);
  fileInput.files = dt.files;
});

clearFileBtn.addEventListener("click", (e) => {
  e.preventDefault();
  e.stopPropagation();
  fileInput.value = "";
  previewImage.hidden = true;
  previewImage.removeAttribute("src");
  uploadEmpty.hidden = false;
  fileChip.hidden = true;
  uploadZone.classList.remove("has-file");
  latestVerification = null;
});

function handleFileSelected(file) {
  if (!file.type.startsWith("image/")) {
    showEmptyState("Unsupported file", "Choose a JPG, PNG, WebP, or another image file.", true);
    return false;
  }
  if (file.size > 10 * 1024 * 1024) {
    showEmptyState("Image is too large", "Choose an image under 10 MB.", true);
    return false;
  }
  previewImage.src = URL.createObjectURL(file);
  previewImage.hidden = false;
  uploadEmpty.hidden = true;
  fileChipName.textContent = file.name;
  fileChip.hidden = false;
  uploadZone.classList.add("has-file");
  return true;
}

/* ---------------- Inline field validation ---------------- */

function setFieldError(groupEl, inputEl, hasError) {
  groupEl.classList.toggle("error", hasError);
  inputEl.classList.toggle("invalid", hasError);
  if (!hasError) inputEl.classList.remove("invalid");
}

function clearFieldErrorOnInput(inputEl, groupEl) {
  inputEl.addEventListener("input", () => setFieldError(groupEl, inputEl, false));
}

clearFieldErrorOnInput(userId, userIdGroup);
clearFieldErrorOnInput(purchaseId, purchaseIdGroup);

/* ---------------- Run verification ---------------- */

checkClaim.addEventListener("click", async () => {
  const value = userId.value.trim().toUpperCase();
  const purchaseValue = purchaseId.value.trim().toUpperCase();
  const image = fileInput.files?.[0];

  let hasError = false;

  if (!image) {
    showEmptyState("Image required", "Upload an image before running OCR verification.", true);
    hasError = true;
  }

  setFieldError(userIdGroup, userId, !value);
  setFieldError(purchaseIdGroup, purchaseId, !purchaseValue);

  if (!value || !purchaseValue) hasError = true;

  if (hasError) {
    if (!value) userId.focus();
    else if (!purchaseValue) purchaseId.focus();
    return;
  }

  setCheckingState(true);
  showLoadingState();

  try {
    const apiVerification = await requestBackendVerification(value, purchaseValue, image);
    latestVerification = apiVerification;
    claimHistory.unshift(latestVerification);
    renderClaim(latestVerification);
    renderSharedPages();
  } catch (error) {
    latestVerification = null;
    showEmptyState(
      "Verification failed",
      error instanceof Error ? error.message : "The backend returned an unknown error.",
      true
    );
    renderSharedPages();
  } finally {
    setCheckingState(false);
  }
});

function showPage(pageId) {
  navItems.forEach((item) => {
    item.classList.toggle("active", item.dataset.pageTarget === pageId);
  });

  pageViews.forEach((view) => {
    const active = view.id === pageId;
    view.classList.toggle("active", active);
    view.hidden = !active;
  });

  renderSharedPages();
}

/* ---------------- Result panel states ---------------- */

function showEmptyState(title, message, isError = false) {
  resultLoading.hidden = true;
  resultDetails.hidden = true;
  resultState.hidden = false;
  resultState.classList.toggle("is-error", isError);
  const strongEl = resultState.querySelector("strong");
  const pEl = resultState.querySelector("p");
  strongEl.textContent = title;
  pEl.textContent = message;
}

function showLoadingState() {
  resultState.hidden = true;
  resultDetails.hidden = true;
  resultLoading.hidden = false;
}

async function requestBackendVerification(value, purchaseValue, image) {
  const formData = new FormData();
  formData.append("user_id", value);
  formData.append("purchase_id", purchaseValue);
  formData.append("image", image);

  let response;
  try {
    response = await fetch(getApiUrl(), {
      method: "POST",
      body: formData,
    });
  } catch {
    throw new Error(
      "Cannot connect to the backend. Start backend/api_server.py and open http://localhost:5000."
    );
  }

  const responseText = await response.text();
  let payload;
  try {
    payload = JSON.parse(responseText);
  } catch {
    throw new Error(
      `Backend returned an invalid response (HTTP ${response.status}). Open the app through http://localhost:5000.`
    );
  }

  if (!response.ok || payload.error) {
    throw new Error(payload.error || `Backend request failed (HTTP ${response.status}).`);
  }

  return {
    user: payload.user,
    purchase: payload.purchase,
    product: payload.product,
    imageName: image.name,
    imageSize: image.size,
    imageType: image.type || "image",
    checkedAt: new Date(),
    decision: payload.decision,
    warranty: payload.warranty,
    ocr: payload.ocr,
    cnn: payload.cnn,
    defect: payload.defect,
    companyProduct: payload.companyProduct,
  };
}

function getApiUrl() {
  return `${getApiBaseUrl()}/api/check-claim`;
}

function getApiBaseUrl() {
  return window.location.protocol === "file:" ? "http://127.0.0.1:5000" : "";
}

function setCheckingState(isChecking) {
  checkClaim.disabled = isChecking;
  btnLabel.textContent = isChecking ? "Processing OCR and CNN..." : "Run OCR Verification";
  btnSpinner.hidden = !isChecking;
}

/* ---------------- Banner variant mapping ---------------- */

function getBannerVariant(decision, warrantyActive) {
  const title = (decision?.title || "").toLowerCase();

  if (decision?.approved && warrantyActive) {
    return { cls: "active", icon: "✓" };
  }
  if (title.includes("expired")) {
    return { cls: "expired", icon: "⚠" };
  }
  if (title.includes("not your product")) {
    return { cls: "warning", icon: "⚠" };
  }
  if (title.includes("not detected") || title.includes("failed") || title.includes("error")) {
    return { cls: "error", icon: "✕" };
  }
  return { cls: "warning", icon: "⚠" };
}

/* ---------------- Main result render ---------------- */

function renderClaim(verification) {
  const { user, purchase, product, imageName, imageSize, imageType, warranty, decision, ocr, cnn, defect, companyProduct } = verification;

  resultThumb.src = previewImage.src || "";
  resultFileName.textContent = imageName;

  resultUser.textContent = user.user_id;
  customerName.textContent = user.name || "-";
  customerEmail.textContent = user.email || "-";
  customerPhone.textContent = user.phone || "-";
  productId.textContent = purchase.product_id || "-";
  modelName.textContent = purchase.model_name || "-";
  category.textContent = product?.category ?? "-";
  purchaseDate.textContent = purchase.purchase_date || "-";
  warrantyEnd.textContent = purchase.warranty_end || "-";
  warrantyPeriod.textContent = product?.warranty_years ? `${product.warranty_years} year(s)` : "-";

  const { cls, icon } = getBannerVariant(decision, warranty?.active);
  decisionBanner.className = `decision-banner ${cls}`;
  bannerIcon.textContent = icon;
  bannerLabel.textContent = decision?.title ?? (cls === "active" ? "Warranty Active" : "Verification Failed");
  bannerMessage.textContent = decision?.message ?? "Image could not be verified against this user product.";

  renderConfidenceBars(cnn);
  renderRawOcrBlock({ imageName, imageSize, imageType, ocr, cnn, defect, companyProduct });

  resultLoading.hidden = true;
  resultState.hidden = true;
  resultDetails.hidden = false;
}

function renderConfidenceBars(cnn) {
  const predictions = Array.isArray(cnn?.topPredictions) ? cnn.topPredictions.slice(0, 3) : [];

  if (!predictions.length || cnn?.error || cnn?.skipped) {
    confidenceSection.hidden = true;
    confidenceList.innerHTML = "";
    return;
  }

  confidenceSection.hidden = false;
  confidenceList.innerHTML = predictions
    .map((p, i) => `
      <div class="confidence-row ${i === 0 ? "" : "muted"}">
        <span class="label">${escapeHtml(p.className)}</span>
        <div class="confidence-bar"><div class="fill" style="width:${Math.min(100, (p.confidence || 0) * 100).toFixed(2)}%"></div></div>
        <span class="value">${formatPercent(p.confidence)}</span>
      </div>
    `)
    .join("");
}

function renderRawOcrBlock({ imageName, imageSize, imageType, ocr, cnn, defect, companyProduct }) {
  rawOcrBlock.hidden = false;

  uploadedImageName.textContent = imageName || "-";
  imageTypeEl.textContent = imageType || "-";
  imageSizeEl.textContent = formatBytes(imageSize);
  detectedProductId.textContent = ocr?.detectedProductId || "-";
  detectedModel.textContent = ocr?.detectedModelName || "-";
  serialNumber.textContent = ocr?.serialNumber || "-";
  brandKeywords.textContent = ocr?.matchMethods
    ? Object.entries(ocr.matchMethods).filter(([, matched]) => matched).map(([method]) => method).join(", ") || "No product match"
    : "-";
  otherKeywords.textContent = formatPercent(cnn?.confidence);

  const isCompanyProduct = Boolean(companyProduct?.confirmed);
  companyProductEl.textContent = isCompanyProduct
    ? `Yes - confirmed by ${companyProduct.method === "ocr" ? "OCR" : "product CNN"}`
    : "No - company brand not confirmed";

  defectCnnEl.textContent = defect?.error
    ? `Defect CNN error: ${defect.error}`
    : defect?.skipped
      ? `Skipped: ${defect.reason ?? "Product model not confirmed"}`
    : defect?.predictedClass
      ? `${defect.predictedClass} (${formatPercent(defect.confidence)})`
      : "-";

  ocrRawText.textContent = ocr?.text || "-";
}

/* ---------------- Shared secondary pages (unchanged behavior) ---------------- */

function renderSharedPages() {
  renderOcrPage();
  renderWarrantyPage();
  renderHistoryPage();
}

function renderOcrPage() {
  if (!latestVerification) {
    ocrPageState.className = "result-state";
    ocrPageState.innerHTML = `
      <svg class="state-icon" viewBox="0 0 48 48" fill="none" xmlns="http://www.w3.org/2000/svg">
        <rect x="6" y="10" width="36" height="26" rx="4" stroke="currentColor" stroke-width="2"/>
        <path d="M14 20h20M14 26h12" stroke="currentColor" stroke-width="2" stroke-linecap="round"/>
      </svg>
      <strong>No OCR result yet</strong>
      <p>Run verification from Claim Intake to show OCR and model-pipeline details here.</p>
    `;
    return;
  }

  ocrPageState.className = "record-card";
  const { cls } = getBannerVariant(latestVerification.decision, latestVerification.warranty?.active);
  ocrPageState.innerHTML = `
    <div class="decision-banner ${cls}">
      <span>${escapeHtml(latestVerification.decision?.title ?? "OCR Verification")}</span>
      <strong>${escapeHtml(latestVerification.decision?.message ?? "Image processed.")}</strong>
    </div>
    ${ocrSummaryMarkup(latestVerification, latestVerification.imageName)}
    ${recordMarkup(latestVerification)}
  `;
}

function renderWarrantyPage() {
  if (!latestVerification) {
    warrantyPageState.className = "result-state";
    warrantyPageState.innerHTML = `
      <svg class="state-icon" viewBox="0 0 48 48" fill="none" xmlns="http://www.w3.org/2000/svg">
        <path d="M24 6l16 7v9c0 10-6.8 17.6-16 20-9.2-2.4-16-10-16-20v-9l16-7z" stroke="currentColor" stroke-width="2" stroke-linejoin="round"/>
        <path d="M18 24l4 4 8-9" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
      </svg>
      <strong>No user selected</strong>
      <p>Enter a user ID in Claim Intake to load the customer, product, and warranty record.</p>
    `;
    return;
  }

  warrantyPageState.className = "record-card";
  warrantyPageState.innerHTML = recordMarkup(latestVerification);
}

function renderHistoryPage() {
  if (!claimHistory.length) {
    historyPageState.className = "result-state";
    historyPageState.innerHTML = `
      <svg class="state-icon" viewBox="0 0 48 48" fill="none" xmlns="http://www.w3.org/2000/svg">
        <path d="M24 8a16 16 0 1 0 11.3 27.3" stroke="currentColor" stroke-width="2" stroke-linecap="round"/>
        <path d="M24 14v10l7 5" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
        <path d="M8 8v8h8" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
      </svg>
      <strong>No claim history</strong>
      <p>Completed user-ID checks will appear here.</p>
    `;
    return;
  }

  historyPageState.className = "history-list";
  historyPageState.innerHTML = claimHistory
    .slice(0, 8)
    .map((verification) => {
      const { user, purchase, imageName, checkedAt, decision } = verification;
      const status = decision?.title ?? "Checked";
      const modelDisplay = purchase.model_name || purchase.product_id || "Product not identified";

      return `
        <article class="history-item">
          <div>
            <strong>${escapeHtml(user.user_id)}</strong>
          </div>
          <div>
            <strong>${escapeHtml(modelDisplay)} | ${escapeHtml(status)}</strong>
            <span>${escapeHtml(imageName)} | ${formatDateTime(checkedAt)}</span>
          </div>
        </article>
      `;
    })
    .join("");
}

function recordMarkup({ user, purchase, product, warranty, decision }) {
  return `
    <div class="details-grid">
      <div>
        <span>User ID</span>
        <strong>${escapeHtml(user.user_id)}</strong>
      </div>
      <div>
        <span>Customer</span>
        <strong>${escapeHtml(user.name)}</strong>
      </div>
      <div>
        <span>Email</span>
        <strong>${escapeHtml(user.email)}</strong>
      </div>
      <div>
        <span>Phone</span>
        <strong>${escapeHtml(user.phone)}</strong>
      </div>
      <div>
        <span>Product ID</span>
        <strong>${escapeHtml(purchase.product_id)}</strong>
      </div>
      <div>
        <span>Model</span>
        <strong>${escapeHtml(purchase.model_name)}</strong>
      </div>
      <div>
        <span>Brand</span>
        <strong>${escapeHtml(product?.brand ?? "-")}</strong>
      </div>
      <div>
        <span>Category</span>
        <strong>${escapeHtml(product?.category ?? "-")}</strong>
      </div>
      <div>
        <span>Purchase Date</span>
        <strong>${escapeHtml(purchase.purchase_date)}</strong>
      </div>
      <div>
        <span>Warranty Up To</span>
        <strong>${escapeHtml(purchase.warranty_end)}</strong>
      </div>
      <div>
        <span>Warranty Period</span>
        <strong>${escapeHtml(product?.warranty_years ? `${product.warranty_years} year(s)` : "-")}</strong>
      </div>
      <div>
        <span>Status</span>
        <strong>${escapeHtml(decision?.title ?? (warranty.active ? "Warranty Active" : "Warranty Expired"))}</strong>
      </div>
    </div>
  `;
}

function ocrSummaryMarkup({ imageName, imageSize, imageType, ocr, cnn, defect, companyProduct }) {
  const isCompanyProduct = Boolean(companyProduct?.confirmed);
  const companyStatus = isCompanyProduct
    ? `Yes - confirmed by ${companyProduct.method === "ocr" ? "OCR" : "product CNN"}`
    : "No - company brand not confirmed";
  const cnnStatus = cnn?.error
    ? `CNN error: ${cnn.error}`
    : cnn?.skipped
      ? `Skipped: ${cnn.reason ?? "Not required"}`
    : cnn?.predictedClass
      ? `${cnn.predictedClass} (${formatPercent(cnn.confidence)})`
      : "-";
  const defectStatus = defect?.error
    ? `Defect CNN error: ${defect.error}`
    : defect?.skipped
      ? `Skipped: ${defect.reason ?? "Product model not confirmed"}`
    : defect?.predictedClass
      ? `${defect.predictedClass} (${formatPercent(defect.confidence)})`
      : "-";
  const defectDecision = defect?.error
    ? "Defect model not available"
    : defect?.skipped
      ? "Defect check skipped"
    : defect?.isDefective
      ? "Defect detected"
      : defect?.isConfident
        ? "No defect detected"
        : "-";
  const topPredictions = Array.isArray(cnn?.topPredictions)
    ? cnn.topPredictions.slice(0, 3).map((item) => `${item.className}: ${formatPercent(item.confidence)}`)
    : [];
  const defectTopPredictions = Array.isArray(defect?.topPredictions)
    ? defect.topPredictions.slice(0, 3).map((item) => `${item.className}: ${formatPercent(item.confidence)}`)
    : [];

  return `
    <div class="ocr-card">
      <div>
        <span>Uploaded Image</span>
        <strong>${escapeHtml(imageName)}</strong>
      </div>
      <div>
        <span>Image Type</span>
        <strong>${escapeHtml(imageType)}</strong>
      </div>
      <div>
        <span>Image Size</span>
        <strong>${formatBytes(imageSize)}</strong>
      </div>
      <div>
        <span>OCR Text</span>
        <strong>${escapeHtml(ocr.text)}</strong>
      </div>
      <div>
        <span>Detected Product ID</span>
        <strong>${escapeHtml(ocr.detectedProductId ?? "-")}</strong>
      </div>
      <div>
        <span>Detected Model</span>
        <strong>${escapeHtml(ocr.detectedModelName ?? "-")}</strong>
      </div>
      <div>
        <span>Serial Number</span>
        <strong>${escapeHtml(ocr.serialNumber ?? "-")}</strong>
      </div>
      <div>
        <span>Product Match Method</span>
        <strong>${escapeHtml(ocr?.matchMethods ? Object.entries(ocr.matchMethods).filter(([, matched]) => matched).map(([method]) => method).join(", ") || "No product match" : "-")}</strong>
      </div>
      <div>
        <span>Classifier Confidence</span>
        <strong>${escapeHtml(formatPercent(cnn?.confidence))}</strong>
      </div>
      <div>
        <span>Company Product</span>
        <strong>${escapeHtml(companyStatus)}</strong>
      </div>
      <div class="wide">
        <span>Model Pipeline Match</span>
        <strong>${escapeHtml(ocr?.matchMethods ? Object.entries(ocr.matchMethods).filter(([, matched]) => matched).map(([method]) => method).join(", ") || "No product match" : "-")}</strong>
      </div>
      <div>
        <span>CNN Prediction</span>
        <strong>${escapeHtml(cnnStatus)}</strong>
      </div>
      <div>
        <span>CNN Top 3</span>
        <strong>${escapeHtml(topPredictions.length ? topPredictions.join(" | ") : "-")}</strong>
      </div>
      <div>
        <span>Defect CNN</span>
        <strong>${escapeHtml(defectStatus)}</strong>
      </div>
      <div>
        <span>Defect Decision</span>
        <strong>${escapeHtml(defectDecision)}</strong>
      </div>
      <div class="wide">
        <span>Defect Top 3</span>
        <strong>${escapeHtml(defectTopPredictions.length ? defectTopPredictions.join(" | ") : "-")}</strong>
      </div>
    </div>
  `;
}

/* ---------------- Formatting helpers ---------------- */

function formatBytes(bytes) {
  if (!bytes) return "0 B";
  const units = ["B", "KB", "MB", "GB"];
  const index = Math.min(Math.floor(Math.log(bytes) / Math.log(1024)), units.length - 1);
  const value = bytes / 1024 ** index;
  return `${value.toFixed(value >= 10 || index === 0 ? 0 : 1)} ${units[index]}`;
}

function formatList(values) {
  return Array.isArray(values) && values.length ? values.join(", ") : "-";
}

function formatPercent(value) {
  return typeof value === "number" ? `${(value * 100).toFixed(2)}%` : "-";
}

function formatDateTime(value) {
  try {
    const d = value instanceof Date ? value : new Date(value);
    if (isNaN(d.getTime())) return String(value ?? "-");
    return new Intl.DateTimeFormat("en-IN", {
      dateStyle: "medium",
      timeStyle: "short"
    }).format(d);
  } catch {
    return String(value ?? "-");
  }
}

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

/* ---------------- Load claim history from backend on startup ---------------- */

async function fetchClaimHistory() {
  const url = `${getApiBaseUrl()}/api/claim-history`;

  try {
    const res = await fetch(url);
    const payload = await res.json();
    if (!res.ok || payload.error) {
      console.warn("Claim history not available", payload?.error);
      return;
    }

    if (Array.isArray(payload.history)) {
      claimHistory.length = 0;
      payload.history.forEach((item) => {
        const ver = {
          user: {
            user_id: item.user_id || "",
            name: item.name || "",
            email: item.email || "",
            phone: item.phone || "",
          },
          purchase: {
            purchase_id: item.purchase_id || "",
            product_id: item.product_id || "",
            model_name: item.model_name || "",
            purchase_date: item.purchase_date || "",
            warranty_end: item.warranty_end || "",
          },
          product: { brand: item.brand || "", category: item.category || "" },
          imageName: item.uploaded_image_name || "",
          checkedAt: (() => {
            if (!item.checked_at) return new Date();
            if (item.checked_at instanceof Date) return item.checked_at;
            if (typeof item.checked_at === "string") {
              const s = item.checked_at.trim();
              const isoLike = s.includes("T") ? s : s.replace(" ", "T");
              const d = new Date(isoLike);
              return isNaN(d.getTime()) ? new Date(s) : d;
            }
            return new Date(item.checked_at);
          })(),
          decision: {
            title: item.decision_title || item.decision_status || "",
            message: item.decision_reason || "",
            approved: Boolean(item.approved),
          },
          ocr: {
            text: item.ocr_text || "",
            detectedProductId: item.detected_product_id || "",
            detectedModelName: item.detected_model_name || "",
            serialNumber: item.serial_number || "",
          },
          cnn: { predictedClass: item.product_cnn_prediction || "", confidence: item.product_cnn_confidence ? Number(item.product_cnn_confidence) : null },
          defect: { predictedClass: item.defect_cnn_prediction || "", confidence: item.defect_cnn_confidence ? Number(item.defect_cnn_confidence) : null },
          warranty: { daysLeft: item.warranty_days_left, active: typeof item.warranty_days_left === "number" ? item.warranty_days_left >= 0 : true },
        };
        claimHistory.push(ver);
      });

      renderSharedPages();
    }
  } catch (e) {
    console.warn("Could not load claim history", e);
  }
}

fetchClaimHistory();
checkBackendHealth();

async function checkBackendHealth() {
  try {
    const response = await fetch(`${getApiBaseUrl()}/api/health`);
    const health = await response.json();
    if (!response.ok || health.status !== "ok" || !health.modelReady || !health.workbookReady) {
      systemStatusText.textContent = "Backend setup incomplete";
      systemStatus.classList.add("offline");
      return;
    }
    systemStatusText.textContent = "Backend pipeline online";
    systemStatus.classList.remove("offline");
  } catch {
    systemStatusText.textContent = "Backend not connected";
    systemStatus.classList.add("offline");
  }
}
