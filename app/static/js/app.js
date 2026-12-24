(() => {
  "use strict";

  const cfg = window.NV_CONFIG || {
    maxFileSizeMb: 15,
    maxMultiSlice: 25,
    confidenceThresholdPct: 70,
    allowedExtensions: ["JPEG", "JPG", "PNG"],
  };

  let uploadMode = "single";
  let selectedFiles = [];
  let currentResult = null;
  let multiBatch = null;

  // Elements
  const navToggle = document.getElementById("navToggle");
  const navLinks = document.getElementById("navLinks");
  const modeTabs = document.querySelectorAll(".mode-tab");
  const dropzone = document.getElementById("dropzone");
  const dropzoneEmpty = document.getElementById("dropzoneEmpty");
  const dropzoneTitle = document.getElementById("dropzoneTitle");
  const fileInput = document.getElementById("fileInput");
  const browseBtn = document.getElementById("browseBtn");
  const previewWrap = document.getElementById("previewWrap");
  const previewGrid = document.getElementById("previewGrid");
  const previewMeta = document.getElementById("previewMeta");
  const uploadError = document.getElementById("uploadError");
  const removeBtn = document.getElementById("removeBtn");
  const analyzeBtn = document.getElementById("analyzeBtn");
  const analyzeSpinner = document.getElementById("analyzeSpinner");
  const loadingPanel = document.getElementById("loadingPanel");

  const analysisEmpty = document.getElementById("analysisEmpty");
  const analysisResults = document.getElementById("analysisResults");
  const multiResults = document.getElementById("multiResults");

  const resClass = document.getElementById("resClass");
  const resFileMeta = document.getElementById("resFileMeta");
  const resConfidence = document.getElementById("resConfidence");
  const resReviewCard = document.getElementById("resReviewCard");
  const resReviewStatus = document.getElementById("resReviewStatus");
  const resReviewReason = document.getElementById("resReviewReason");
  const resTimestamp = document.getElementById("resTimestamp");
  const downloadPdfBtn = document.getElementById("downloadPdfBtn");

  const flagBanner = document.getElementById("flagBanner");
  const flagBannerIcon = document.getElementById("flagBannerIcon");
  const flagBannerTitle = document.getElementById("flagBannerTitle");
  const flagBannerText = document.getElementById("flagBannerText");

  const probBars = document.getElementById("probBars");
  const gaugeProgress = document.getElementById("gaugeProgress");
  const gaugePercent = document.getElementById("gaugePercent");
  const gaugeClass = document.getElementById("gaugeClass");

  const resOrigImg = document.getElementById("resOrigImg");
  const resGradcamImg = document.getElementById("resGradcamImg");
  const expandGradcamBtn = document.getElementById("expandGradcamBtn");
  const gradcamBadge = document.getElementById("gradcamBadge");
  const resSummary = document.getElementById("resSummary");

  const modal = document.getElementById("imageModal");
  const modalBackdrop = document.getElementById("modalBackdrop");
  const modalClose = document.getElementById("modalClose");
  const modalTitle = document.getElementById("modalTitle");
  const modalImg = document.getElementById("modalImg");
  const modalCaption = document.getElementById("modalCaption");

  // Separate Page / Slide Navigation
  const VALID_PAGES = ["home", "analysis", "performance"];
  const pageViews = document.querySelectorAll(".page-view");

  function showPage(pageName, updateHash = true) {
    const target = VALID_PAGES.includes(pageName) ? pageName : "home";
    pageViews.forEach((sec) => {
      sec.classList.toggle("active", sec.dataset.page === target);
    });
    navLinks.querySelectorAll(".nav-link").forEach((a) => {
      a.classList.toggle("active", a.dataset.nav === target);
    });
    navLinks.classList.remove("open");
    navToggle.setAttribute("aria-expanded", "false");
    if (updateHash && window.location.hash !== `#${target}`) {
      history.pushState({ page: target }, "", `#${target}`);
    }
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  document.querySelectorAll("[data-nav]").forEach((el) => {
    el.addEventListener("click", (e) => {
      e.preventDefault();
      showPage(el.dataset.nav);
    });
  });

  window.addEventListener("hashchange", () => {
    const hashPage = (window.location.hash || "#home").replace("#", "").toLowerCase();
    showPage(hashPage, false);
  });

  // Patient / Case Detail Inputs (session memory only)
  const patientNameEl = document.getElementById("patientName");
  const patientPhoneEl = document.getElementById("patientPhone");
  const patientAgeEl = document.getElementById("patientAge");
  const patientGenderEl = document.getElementById("patientGender");
  const scanDateEl = document.getElementById("scanDate");
  const scanTimeEl = document.getElementById("scanTime");
  const patientSummaryBar = document.getElementById("patientSummaryBar");

  // Auto-populate current local Date and Time on page load
  (function initLocalDateTime() {
    const now = new Date();
    const yyyy = now.getFullYear();
    const mm = String(now.getMonth() + 1).padStart(2, "0");
    const dd = String(now.getDate()).padStart(2, "0");
    const hh = String(now.getHours()).padStart(2, "0");
    const min = String(now.getMinutes()).padStart(2, "0");
    if (scanDateEl && !scanDateEl.value) scanDateEl.value = `${yyyy}-${mm}-${dd}`;
    if (scanTimeEl && !scanTimeEl.value) scanTimeEl.value = `${hh}:${min}`;
  })();

  function getPatientInfo() {
    return {
      name: (patientNameEl ? patientNameEl.value : "").trim(),
      phone: (patientPhoneEl ? patientPhoneEl.value : "").trim(),
      age: (patientAgeEl ? patientAgeEl.value : "").trim(),
      gender: (patientGenderEl ? patientGenderEl.value : "").trim(),
      date: (scanDateEl ? scanDateEl.value : "").trim(),
      time: (scanTimeEl ? scanTimeEl.value : "").trim(),
    };
  }

  function renderPatientSummaryBar(info) {
    if (!patientSummaryBar) return;
    const p = info || getPatientInfo();
    const parts = [];
    if (p.name) parts.push(`<span><strong>Patient:</strong> ${escapeHtml(p.name)}</span>`);
    if (p.phone) parts.push(`<span><strong>Phone:</strong> ${escapeHtml(p.phone)}</span>`);
    if (p.age) parts.push(`<span><strong>Age:</strong> ${escapeHtml(p.age)} yrs</span>`);
    if (p.gender) parts.push(`<span><strong>Gender:</strong> ${escapeHtml(p.gender)}</span>`);
    if (p.date) parts.push(`<span><strong>Date:</strong> ${escapeHtml(p.date)}</span>`);
    if (p.time) parts.push(`<span><strong>Time:</strong> ${escapeHtml(p.time)}</span>`);
    if (parts.length) {
      patientSummaryBar.innerHTML = parts.join("");
      patientSummaryBar.classList.remove("hidden");
    } else {
      patientSummaryBar.classList.add("hidden");
    }
  }

  function escapeHtml(str) {
    return String(str).replace(/[&<>"']/g, (ch) => ({
      "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
    }[ch]));
  }

  // Mobile nav toggle
  navToggle.addEventListener("click", () => {
    const open = navLinks.classList.toggle("open");
    navToggle.setAttribute("aria-expanded", open ? "true" : "false");
  });

  // Respect initial hash on page load (default: home)
  const initialHash = (window.location.hash || "#home").replace("#", "").toLowerCase();
  showPage(VALID_PAGES.includes(initialHash) ? initialHash : "home", false);

  // Mode toggle
  modeTabs.forEach((tab) => {
    tab.addEventListener("click", () => {
      uploadMode = tab.dataset.mode;
      modeTabs.forEach((t) => {
        const isActive = t === tab;
        t.classList.toggle("active", isActive);
        t.setAttribute("aria-selected", isActive ? "true" : "false");
      });
      fileInput.multiple = uploadMode === "multi";
      dropzoneTitle.textContent =
        uploadMode === "multi"
          ? "Drag and drop multiple MRI slices here"
          : "Drag and drop your MRI image here";
      clearSelection();
    });
  });

  function showError(msg) {
    uploadError.textContent = msg;
    uploadError.classList.remove("hidden");
  }

  function clearError() {
    uploadError.textContent = "";
    uploadError.classList.add("hidden");
  }

  function validateFileClient(file) {
    const parts = (file.name || "").split(".");
    const ext = parts.length > 1 ? parts.pop().toLowerCase() : "";
    if (!["png", "jpg", "jpeg"].includes(ext)) {
      return `Unsupported file format '${file.name}'. Only PNG, JPG, and JPEG images are supported.`;
    }
    if (file.size > cfg.maxFileSizeMb * 1024 * 1024) {
      return `File '${file.name}' exceeds the ${cfg.maxFileSizeMb} MB limit.`;
    }
    if (file.size === 0) {
      return `File '${file.name}' is empty.`;
    }
    return null;
  }

  function clearSelection() {
    selectedFiles = [];
    fileInput.value = "";
    previewGrid.innerHTML = "";
    previewMeta.textContent = "";
    previewWrap.classList.add("hidden");
    dropzoneEmpty.classList.remove("hidden");
    removeBtn.classList.add("hidden");
    analyzeBtn.disabled = true;
    clearError();
  }

  function handleFiles(fileList) {
    clearError();
    const files = Array.from(fileList || []);
    if (!files.length) return;

    if (uploadMode === "single" && files.length > 1) {
      showError("Single mode accepts 1 MRI image. Switch to Multi-Slice Analysis to upload multiple slices.");
      return;
    }
    if (uploadMode === "multi" && files.length > cfg.maxMultiSlice) {
      showError(`Maximum ${cfg.maxMultiSlice} slices are allowed per multi-slice batch.`);
      return;
    }

    for (const f of files) {
      const err = validateFileClient(f);
      if (err) {
        showError(err);
        return;
      }
    }

    selectedFiles = uploadMode === "single" ? [files[0]] : files;
    previewGrid.innerHTML = "";
    const totalKb = selectedFiles.reduce((acc, f) => acc + f.size, 0) / 1024;
    selectedFiles.forEach((f) => {
      const item = document.createElement("div");
      item.className = "preview-item";
      const img = document.createElement("img");
      img.alt = f.name;
      const reader = new FileReader();
      reader.onload = (e) => { img.src = e.target.result; };
      reader.readAsDataURL(f);
      const caption = document.createElement("span");
      caption.textContent = f.name;
      item.appendChild(img);
      item.appendChild(caption);
      previewGrid.appendChild(item);
    });

    previewMeta.textContent =
      selectedFiles.length === 1
        ? `Selected: ${selectedFiles[0].name} (${totalKb.toFixed(1)} KB)`
        : `Selected ${selectedFiles.length} MRI slices (${(totalKb / 1024).toFixed(2)} MB total)`;

    dropzoneEmpty.classList.add("hidden");
    previewWrap.classList.remove("hidden");
    removeBtn.classList.remove("hidden");
    analyzeBtn.disabled = false;
  }

  browseBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    fileInput.click();
  });
  dropzone.addEventListener("click", () => {
    if (!selectedFiles.length) fileInput.click();
  });
  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });
  fileInput.addEventListener("change", () => handleFiles(fileInput.files));

  ["dragenter", "dragover"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropzone.classList.add("dragover");
    });
  });
  ["dragleave", "drop"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropzone.classList.remove("dragover");
    });
  });
  dropzone.addEventListener("drop", (e) => {
    handleFiles(e.dataTransfer.files);
  });

  removeBtn.addEventListener("click", clearSelection);

  function setBusy(busy) {
    analyzeBtn.disabled = busy || !selectedFiles.length;
    analyzeSpinner.classList.toggle("hidden", !busy);
    loadingPanel.classList.toggle("hidden", !busy);
    analyzeBtn.querySelector(".btn-label").textContent = busy ? "Analyzing..." : "Analyze MRI";
  }

  function renderSingleResult(data) {
    currentResult = data;
    analysisEmpty.classList.add("hidden");
    analysisResults.classList.remove("hidden");

    const confPct = Number(data.confidence || 0) * 100;
    renderPatientSummaryBar(data.patient_info || getPatientInfo());
    resClass.textContent = data.predicted_class;
    const dims = Array.isArray(data.image_dimensions) ? `${data.image_dimensions[0]}x${data.image_dimensions[1]} px` : "";
    resFileMeta.textContent = dims ? `${data.filename} (${dims})` : data.filename;
    resConfidence.textContent = `${confPct.toFixed(2)}%`;
    const calInfo = data.calibration;
    const confSub = resConfidence.nextElementSibling;
    if (confSub && calInfo && calInfo.temperature && Math.abs(calInfo.temperature - 1.0) > 0.005) {
      confSub.textContent = `Calibrated (T=${calInfo.temperature}) · raw ${Number(calInfo.raw_confidence_percent).toFixed(2)}% · not diagnostic accuracy`;
    } else if (confSub) {
      confSub.textContent = "Softmax score (not diagnostic accuracy)";
    }
    resTimestamp.textContent = data.analysis_date_utc || "";

    const flagged = Boolean(data.review && data.review.flagged);
    const topStrip = document.getElementById("topReviewStrip");
    const topTitle = document.getElementById("topReviewTitle");
    const topReason = document.getElementById("topReviewReason");
    const topBadge = document.getElementById("topReviewBadge");
    if (topStrip && topTitle && topReason && topBadge) {
      topStrip.classList.toggle("is-flagged", flagged);
      topStrip.classList.toggle("is-unflagged", !flagged);
      topTitle.textContent = data.review.status;
      topReason.textContent = `${data.predicted_class} (${confPct.toFixed(2)}%) — ${data.review.reason}`;
      topBadge.className = `status-chip ${flagged ? "warn" : "ok"}`;
      topBadge.textContent = flagged ? "Doctor Review Required" : "Not Flagged (Rule)";
    }
    resReviewCard.classList.toggle("is-flagged", flagged);
    resReviewCard.classList.toggle("is-unflagged", !flagged);
    resReviewStatus.textContent = data.review.status;
    resReviewReason.textContent = flagged ? "Requires qualified review" : `>= ${cfg.confidenceThresholdPct}% rule (not confirmed healthy)`;

    flagBanner.classList.toggle("is-unflagged", !flagged);
    flagBannerIcon.textContent = flagged ? "!" : "\u2713";
    flagBannerTitle.textContent = data.review.status;
    flagBannerText.textContent = data.review.reason;

    // Probability bars (animated)
    probBars.innerHTML = "";
    (data.sorted_probabilities || []).forEach((item) => {
      const row = document.createElement("div");
      row.className = "prob-row" + (item.is_top ? " is-top" : "");

      const lbl = document.createElement("div");
      lbl.className = "prob-label";
      lbl.textContent = item.class_name;

      const track = document.createElement("div");
      track.className = "prob-track";
      const fill = document.createElement("div");
      fill.className = "prob-fill";
      const pctExact = Number(item.probability || 0) * 100;
      track.appendChild(fill);

      const pctEl = document.createElement("div");
      pctEl.className = "prob-pct";
      pctEl.textContent = `${pctExact.toFixed(2)}%`;

      row.appendChild(lbl);
      row.appendChild(track);
      row.appendChild(pctEl);
      probBars.appendChild(row);

      requestAnimationFrame(() => {
        fill.style.width = `${Math.max(0.6, Math.min(100, pctExact))}%`;
      });
    });

    // Circular confidence gauge
    const circumference = 2 * Math.PI * 80;
    const offset = circumference * (1 - Math.max(0, Math.min(1, Number(data.confidence || 0))));
    gaugeProgress.style.strokeDasharray = `${circumference}`;
    gaugeProgress.style.stroke = flagged ? "#d97706" : "#0d9488";
    requestAnimationFrame(() => {
      gaugeProgress.style.strokeDashoffset = `${offset}`;
    });
    gaugePercent.textContent = `${confPct.toFixed(2)}%`;
    gaugeClass.textContent = data.predicted_class;

    // Grad-CAM side by side
    resOrigImg.src = data.original_image_url || "";
    if (data.gradcam_available && data.gradcam_image_url) {
      resGradcamImg.src = data.gradcam_image_url;
      resGradcamImg.classList.remove("hidden");
      expandGradcamBtn.classList.remove("hidden");
      gradcamBadge.textContent = "Grad-CAM Ready";
    } else {
      resGradcamImg.src = "";
      resGradcamImg.classList.add("hidden");
      expandGradcamBtn.classList.add("hidden");
      gradcamBadge.textContent = "Unavailable";
    }

    // Dynamic Doctor-Friendly Structured Summary
    resSummary.innerHTML = "";
    const ss = data.structured_summary;
    if (ss) {
      const pClass = ss.priority_code === "priority" ? "warn" : ss.priority_code === "caution" ? "warn" : "ok";
      const header = document.createElement("div");
      header.className = "doc-sum-header";
      header.innerHTML = `<span class="status-chip ${pClass}">${ss.priority_level}</span><strong>${ss.headline}</strong>`;

      const grid = document.createElement("div");
      grid.className = "doc-sum-grid";

      const ctxBox = document.createElement("div");
      ctxBox.className = "doc-sum-box";
      ctxBox.innerHTML = `<h4>What This Category Indicates</h4><p>${ss.what_it_is}</p><p class="doc-sum-sub"><strong>Model Differential:</strong> ${ss.differential_note}</p>`;

      const chkBox = document.createElement("div");
      chkBox.className = "doc-sum-box";
      const ul = document.createElement("ul");
      (ss.doctor_checklist || []).forEach((item) => {
        const li = document.createElement("li");
        li.textContent = item;
        ul.appendChild(li);
      });
      chkBox.innerHTML = `<h4>Suggested Radiologist Review Steps</h4>`;
      chkBox.appendChild(ul);

      grid.appendChild(ctxBox);
      grid.appendChild(chkBox);

      const foot = document.createElement("p");
      foot.className = "doc-sum-closing";
      foot.textContent = ss.closing_note;

      resSummary.appendChild(header);
      resSummary.appendChild(grid);
      resSummary.appendChild(foot);
    } else {
      String(data.summary || "")
        .split(/\n\n+/)
        .filter(Boolean)
        .forEach((para) => {
          const p = document.createElement("p");
          p.textContent = para;
          resSummary.appendChild(p);
        });
    }
  }

  function renderMultiConfidenceSvg(slices) {
    const container = document.getElementById("multiConfidenceChart");
    if (!slices.length) {
      container.innerHTML = "";
      return;
    }
    const w = Math.max(640, slices.length * 56 + 90);
    const h = 230;
    const padL = 48, padR = 24, padT = 20, padB = 40;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;
    const stepX = slices.length > 1 ? plotW / (slices.length - 1) : plotW / 2;

    const yForPct = (pct) => padT + plotH * (1 - pct / 100);
    const threshY = yForPct(cfg.confidenceThresholdPct);

    const points = slices.map((s, i) => {
      const x = slices.length > 1 ? padL + i * stepX : padL + plotW / 2;
      const y = yForPct(Number(s.confidence || 0) * 100);
      return { x, y, s };
    });

    const poly = points.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ");
    const gridLines = [0, 25, 50, 75, 100]
      .map((v) => {
        const y = yForPct(v).toFixed(1);
        return `<line x1="${padL}" y1="${y}" x2="${w - padR}" y2="${y}" stroke="#e2e8f0" stroke-dasharray="3 3"/>
                <text x="${padL - 8}" y="${Number(y) + 4}" text-anchor="end" font-size="11" fill="#64748b">${v}%</text>`;
      })
      .join("");

    const dots = points
      .map((p) => {
        const color = p.s.review && p.s.review.flagged ? "#d97706" : "#0d9488";
        return `<circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="5.5" fill="${color}" stroke="#fff" stroke-width="2">
                  <title>Slice ${p.s.slice_number}: ${p.s.predicted_class} (${(p.s.confidence * 100).toFixed(2)}%)</title>
                </circle>
                <text x="${p.x.toFixed(1)}" y="${h - 14}" text-anchor="middle" font-size="11" fill="#334155">S${p.s.slice_number}</text>`;
      })
      .join("");

    container.innerHTML = `
      <svg viewBox="0 0 ${w} ${h}" width="100%" style="max-height:240px; min-width:${Math.min(w, 600)}px;">
        ${gridLines}
        <line x1="${padL}" y1="${threshY.toFixed(1)}" x2="${w - padR}" y2="${threshY.toFixed(1)}" stroke="#f59e0b" stroke-width="1.5" stroke-dasharray="6 4"/>
        <text x="${w - padR}" y="${(threshY - 6).toFixed(1)}" text-anchor="end" font-size="10.5" font-weight="700" fill="#b45309">${cfg.confidenceThresholdPct}% experimental threshold</text>
        ${points.length > 1 ? `<polyline points="${poly}" fill="none" stroke="#0f5cc0" stroke-width="2.6" stroke-linejoin="round"/>` : ""}
        ${dots}
      </svg>`;
  }

  function renderMultiResults(batch) {
    multiBatch = batch;
    analysisEmpty.classList.add("hidden");
    multiResults.classList.remove("hidden");

    document.getElementById("msTotal").textContent = batch.total_analyzed;
    document.getElementById("msFlagged").textContent = batch.flagged_count;
    document.getElementById("msUnflagged").textContent = batch.unflagged_count;
    document.getElementById("msErrors").textContent = batch.error_count;

    renderMultiConfidenceSvg(batch.slices || []);

    // Flagged slice gallery
    const galleryWrap = document.getElementById("msFlaggedGalleryWrap");
    const gallery = document.getElementById("msFlaggedGallery");
    gallery.innerHTML = "";
    const flaggedSlices = (batch.slices || []).filter((s) => s.review && s.review.flagged);
    if (flaggedSlices.length) {
      galleryWrap.classList.remove("hidden");
      flaggedSlices.forEach((s) => {
        const tile = document.createElement("div");
        tile.className = "gallery-tile";
        tile.innerHTML = `
          <img src="${s.original_image_url || ""}" alt="Flagged slice ${s.slice_number}" />
          <h4>Slice #${s.slice_number}: ${s.predicted_class}</h4>
          <p>${(s.confidence * 100).toFixed(2)}% &middot; ${s.review.reason}</p>`;
        tile.addEventListener("click", () => {
          renderSingleResult(s);
          analysisResults.scrollIntoView({ behavior: "smooth", block: "start" });
        });
        gallery.appendChild(tile);
      });
    } else {
      galleryWrap.classList.add("hidden");
    }

    // Slice table
    const tbody = document.getElementById("msTableBody");
    tbody.innerHTML = "";
    (batch.slices || []).forEach((s) => {
      const tr = document.createElement("tr");
      const flagged = Boolean(s.review && s.review.flagged);
      tr.innerHTML = `
        <td><strong>#${s.slice_number}</strong></td>
        <td>${s.filename}</td>
        <td><strong>${s.predicted_class}</strong></td>
        <td>${(s.confidence * 100).toFixed(2)}%</td>
        <td><span class="status-chip ${flagged ? "warn" : "ok"}">${flagged ? "Flagged" : "Not Flagged"}</span></td>
        <td><button type="button" class="btn btn-secondary btn-sm">Inspect</button></td>`;
      tr.querySelector("button").addEventListener("click", () => {
        renderSingleResult(s);
        analysisResults.scrollIntoView({ behavior: "smooth", block: "start" });
      });
      tbody.appendChild(tr);
    });

    // Errors list if any
    const errEl = document.getElementById("msErrorsList");
    if (batch.errors && batch.errors.length) {
      errEl.textContent = "Processing errors: " + batch.errors.map((e) => `${e.filename} (${e.error})`).join(" | ");
      errEl.classList.remove("hidden");
    } else {
      errEl.classList.add("hidden");
    }

    // Auto-select first flagged slice (or first slice)
    if (batch.slices && batch.slices.length) {
      renderSingleResult(flaggedSlices[0] || batch.slices[0]);
    }
  }

  analyzeBtn.addEventListener("click", async () => {
    if (!selectedFiles.length) return;
    clearError();
    setBusy(true);

    try {
      const formData = new FormData();
      const patientInfo = getPatientInfo();
      formData.append("patient_name", patientInfo.name);
      formData.append("patient_phone", patientInfo.phone);
      formData.append("patient_age", patientInfo.age);
      formData.append("patient_gender", patientInfo.gender);
      formData.append("scan_date", patientInfo.date);
      formData.append("scan_time", patientInfo.time);
      let endpoint = "/api/analyze";
      if (uploadMode === "single") {
        formData.append("file", selectedFiles[0]);
      } else {
        endpoint = "/api/analyze-multi";
        selectedFiles.forEach((f) => formData.append("files", f));
      }

      const resp = await fetch(endpoint, { method: "POST", body: formData });
      const data = await resp.json();
      if (!resp.ok) {
        showError(data.error || "Analysis failed. Please try again with a valid MRI image.");
        return;
      }

      if (uploadMode === "single") {
        multiResults.classList.add("hidden");
        renderSingleResult(data);
      } else {
        renderMultiResults(data);
      }
      const resultsHeading = document.getElementById("resultsHeadingWrap");
      if (resultsHeading) resultsHeading.scrollIntoView({ behavior: "smooth", block: "start" });
    } catch (err) {
      showError("Network or server error while analyzing MRI image. Please verify the server is running.");
    } finally {
      setBusy(false);
    }
  });

  // PDF Download
  downloadPdfBtn.addEventListener("click", async () => {
    if (!currentResult) return;
    if (currentResult.report_token) {
      window.location.href = `/api/report-pdf/${encodeURIComponent(currentResult.report_token)}`;
      return;
    }
    try {
      const resp = await fetch("/api/report-pdf", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ result: currentResult }),
      });
      if (!resp.ok) {
        showError("Unable to generate PDF report.");
        return;
      }
      const blob = await resp.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "NeuroVision_AI_Report.pdf";
      a.click();
      URL.revokeObjectURL(url);
    } catch (_e) {
      showError("Error downloading PDF report.");
    }
  });

  // Lightbox Modal
  document.querySelectorAll(".expand-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (!currentResult) return;
      const target = btn.dataset.target;
      if (target === "gradcam" && currentResult.gradcam_image_url) {
        modalTitle.textContent = "Grad-CAM Visualization";
        modalImg.src = currentResult.gradcam_image_url;
        modalCaption.textContent = "Warm tones highlight regions that influenced the EfficientNetB0 prediction. Not a confirmed lesion boundary.";
      } else {
        modalTitle.textContent = "Original MRI Image";
        modalImg.src = currentResult.original_image_url;
        modalCaption.textContent = "Preprocessed 224x224 ROI-cropped MRI image supplied to EfficientNetB0.";
      }
      modal.classList.remove("hidden");
    });
  });

  function closeModal() {
    modal.classList.add("hidden");
  }
  modalClose.addEventListener("click", closeModal);
  modalBackdrop.addEventListener("click", closeModal);
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") closeModal();
  });
})();
