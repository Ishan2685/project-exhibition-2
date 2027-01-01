const state = {
  selectedFile: null,
  previewUrl: null,
};

const el = {
  mainCard: document.getElementById("mainCard"),
  uploadView: document.getElementById("uploadView"),
  loadingView: document.getElementById("loadingView"),
  resultView: document.getElementById("resultView"),
  dropzone: document.getElementById("dropzone"),
  fileInput: document.getElementById("fileInput"),
  dropzoneEmpty: document.getElementById("dropzoneEmpty"),
  dropzonePreview: document.getElementById("dropzonePreview"),
  localPreviewImg: document.getElementById("localPreviewImg"),
  previewFileName: document.getElementById("previewFileName"),
  clearFileBtn: document.getElementById("clearFileBtn"),
  analyzeBtn: document.getElementById("analyzeBtn"),
  errorBox: document.getElementById("errorBox"),
  statusBanner: document.getElementById("statusBanner"),
  statusIcon: document.getElementById("statusIcon"),
  statusTitle: document.getElementById("statusTitle"),
  statusSubtitle: document.getElementById("statusSubtitle"),
  metricProb: document.getElementById("metricProb"),
  metricThreshold: document.getElementById("metricThreshold"),
  metricClass: document.getElementById("metricClass"),
  resOriginalImg: document.getElementById("resOriginalImg"),
  resPreprocessedImg: document.getElementById("resPreprocessedImg"),
  resGradcamImg: document.getElementById("resGradcamImg"),
  gradcamNote: document.getElementById("gradcamNote"),
  resetBtn: document.getElementById("resetBtn"),
  lightbox: document.getElementById("lightbox"),
  lightboxBackdrop: document.getElementById("lightboxBackdrop"),
  lightboxClose: document.getElementById("lightboxClose"),
  lightboxCaption: document.getElementById("lightboxCaption"),
  lightboxImg: document.getElementById("lightboxImg"),
};

function showError(msg) {
  el.errorBox.textContent = msg;
  el.errorBox.classList.remove("hidden");
}

function clearError() {
  el.errorBox.textContent = "";
  el.errorBox.classList.add("hidden");
}

function showView(view) {
  el.uploadView.classList.toggle("hidden", view !== "upload");
  el.loadingView.classList.toggle("hidden", view !== "loading");
  el.resultView.classList.toggle("hidden", view !== "result");
  el.mainCard.classList.toggle("is-result", view === "result");
}

function setSelectedFile(file) {
  clearError();
  if (!file) {
    if (state.previewUrl) {
      URL.revokeObjectURL(state.previewUrl);
      state.previewUrl = null;
    }
    state.selectedFile = null;
    el.fileInput.value = "";
    el.dropzoneEmpty.classList.remove("hidden");
    el.dropzonePreview.classList.add("hidden");
    el.analyzeBtn.classList.add("hidden");
    el.analyzeBtn.disabled = true;
    return;
  }

  if (!/\.(png|jpe?g)$/i.test(file.name)) {
    showError("Unsupported file type. Upload a PNG, JPG, or JPEG X-ray.");
    return;
  }

  if (state.previewUrl) {
    URL.revokeObjectURL(state.previewUrl);
  }
  state.selectedFile = file;
  state.previewUrl = URL.createObjectURL(file);
  el.localPreviewImg.src = state.previewUrl;
  el.previewFileName.textContent = file.name;
  el.dropzoneEmpty.classList.add("hidden");
  el.dropzonePreview.classList.remove("hidden");
  el.analyzeBtn.classList.remove("hidden");
  el.analyzeBtn.disabled = false;
}

function renderResult(data) {
  const prob = Number(data.probability);
  const threshold = Number(data.threshold);
  const isTb = Boolean(data.is_tb);

  el.statusBanner.className = `status-banner ${isTb ? "tb" : "normal"}`;
  el.statusIcon.textContent = isTb ? "!" : "✓";
  el.statusTitle.textContent = isTb
    ? "Flagged for Tuberculosis review"
    : "Normal (below threshold)";
  el.statusSubtitle.textContent = `p(TB) = ${prob.toFixed(4)} (${
    isTb ? "at or above" : "below"
  } threshold ${threshold.toFixed(4)}).`;

  el.metricProb.textContent = prob.toFixed(4);
  el.metricThreshold.textContent = threshold.toFixed(4);
  el.metricClass.textContent = isTb ? "TB Flagged" : "Normal";
  el.metricClass.className = `metric-value ${isTb ? "is-tb" : "is-normal"}`;

  el.resOriginalImg.src = data.original_image;
  el.resPreprocessedImg.src = data.preprocessed_image;

  const gradcamCard = el.resGradcamImg.closest(".image-card");
  if (data.gradcam_image) {
    el.resGradcamImg.src = data.gradcam_image;
    gradcamCard.classList.remove("hidden");
    el.gradcamNote.classList.add("hidden");
  } else {
    gradcamCard.classList.add("hidden");
    el.gradcamNote.textContent = `Grad-CAM unavailable: ${data.gradcam_error || "Error"}`;
    el.gradcamNote.classList.remove("hidden");
  }

  showView("result");
}

async function analyzeImage() {
  if (!state.selectedFile) return;
  clearError();
  showView("loading");

  const formData = new FormData();
  formData.append("file", state.selectedFile);
  formData.append("mode", "screening");

  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      body: formData,
    });
    const payload = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(payload.error || `Server error (${res.status})`);
    }
    renderResult(payload);
  } catch (err) {
    showView("upload");
    showError(err.message || "Failed to analyze image.");
  }
}

function openLightbox(src, caption) {
  if (!src) return;
  el.lightboxImg.src = src;
  el.lightboxCaption.textContent = caption || "";
  el.lightbox.classList.remove("hidden");
}

function closeLightbox() {
  el.lightbox.classList.add("hidden");
  el.lightboxImg.src = "";
}

el.dropzone.addEventListener("click", (e) => {
  if (e.target.closest("#clearFileBtn")) return;
  el.fileInput.click();
});

el.dropzone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    el.fileInput.click();
  }
});

el.fileInput.addEventListener("change", () => {
  const file = el.fileInput.files?.[0];
  if (file) setSelectedFile(file);
});

["dragenter", "dragover"].forEach((evt) => {
  el.dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    el.dropzone.classList.add("dragover");
  });
});

["dragleave", "drop"].forEach((evt) => {
  el.dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    el.dropzone.classList.remove("dragover");
  });
});

el.dropzone.addEventListener("drop", (e) => {
  const file = e.dataTransfer?.files?.[0];
  if (file) setSelectedFile(file);
});

el.clearFileBtn.addEventListener("click", (e) => {
  e.stopPropagation();
  setSelectedFile(null);
});

el.analyzeBtn.addEventListener("click", analyzeImage);

el.resetBtn.addEventListener("click", () => {
  setSelectedFile(null);
  showView("upload");
});

document.querySelectorAll(".image-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    const img = btn.querySelector("img");
    openLightbox(img?.src, btn.dataset.caption);
  });
});

el.lightboxBackdrop.addEventListener("click", closeLightbox);
el.lightboxClose.addEventListener("click", closeLightbox);
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && !el.lightbox.classList.contains("hidden")) {
    closeLightbox();
  }
});
