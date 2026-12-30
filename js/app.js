/**
 * app.js
 * ------
 * Creator Studio Pro frontend controller:
 * - Instant sample presets
 * - Live YouTube thumbnail & feed card preview
 * - Custom Upload Day pills, sliders, and switches
 * - Live SEO Health calculation & clickable tag/power-word pills
 * - Real-time & on-demand ML inference (works offline via file://, localhost, & GitHub Pages)
 */

(function () {
  "use strict";

  const HIGH_POWER_WORDS = [
    "tutorial", "ultimate", "how to", "complete guide", "viral", "trending",
    "secrets", "tips & tricks", "python", "ai", "machine learning",
    "step by step", "beginners", "masterclass", "deep dive",
  ];

  const RECOMMENDED_TAGS = [
    "tutorial", "2024", "how to", "trending", "viral", "beginner",
    "advanced", "tips", "tricks", "guide", "learn", "free", "best",
  ];

  const CLASS_META = {
    High: {
      cls: "kpi-tier-high",
      color: "#22C55E",
      range: ">100K views",
      note: "Top-tier launch trajectory",
    },
    Medium: {
      cls: "kpi-tier-medium",
      color: "#F59E0B",
      range: "10K–100K views",
      note: "Solid mid-tier reach potential",
    },
    Low: {
      cls: "kpi-tier-low",
      color: "#FF3B47",
      range: "<10K views",
      note: "High optimisation headroom",
    },
  };

  const PRESETS = {
    ai_guide: {
      title: "How to Build an AI App in 30 Days — Complete Guide",
      description:
        "In this video I walk through everything you need to build a full AI-powered application from scratch. Subscribe for weekly uploads!",
      tags: "ai, tutorial, how to, machine learning, python, beginner, guide, 2024",
      category: "Education",
      durationMin: 12,
      uploadDay: "Thursday",
      uploadHour: 16,
      brightness: 0.70,
      hasFace: true,
      hasText: true,
      isTrending: false,
      isSeasonal: false,
      subscribers: 5000,
      channelViews: 200000,
      numVideos: 30,
      channelAgeDays: 365,
      avgViewsHist: 3000,
      avgLikes: 120,
      avgComments: 15,
    },
    viral_tech: {
      title: "Ultimate Python AI Masterclass 2024 — Complete Step by Step Guide",
      description:
        "Learn how to build production AI agents, full-stack apps, and machine learning workflows from scratch with real-world examples and source code.",
      tags: "python, ai, tutorial, masterclass, how to, viral, trending, guide, 2024, learn, best, free",
      category: "Tech",
      durationMin: 24,
      uploadDay: "Saturday",
      uploadHour: 18,
      brightness: 0.85,
      hasFace: true,
      hasText: true,
      isTrending: true,
      isSeasonal: true,
      subscribers: 250000,
      channelViews: 14000000,
      numVideos: 180,
      channelAgeDays: 1460,
      avgViewsHist: 95000,
      avgLikes: 6200,
      avgComments: 480,
    },
    small_vlog: {
      title: "my weekend vlog",
      description: "Just hanging out.",
      tags: "vlog, daily",
      category: "Fashion",
      durationMin: 4,
      uploadDay: "Monday",
      uploadHour: 3,
      brightness: 0.25,
      hasFace: false,
      hasText: false,
      isTrending: false,
      isSeasonal: false,
      subscribers: 120,
      channelViews: 1400,
      numVideos: 6,
      channelAgeDays: 45,
      avgViewsHist: 85,
      avgLikes: 3,
      avgComments: 0,
    },
  };

  let mlEngine = null;
  let lastFeatureImportances = [];
  let activeFiFilter = "all";
  let toastTimer = null;

  const $ = (id) => document.getElementById(id);

  // Elements
  const engineStatusEl = $("engine-status");
  const alertBannerEl = $("alert-banner");
  const predictBtn = $("predict-btn");
  const resultsSectionEl = $("results-section");
  const toastEl = $("toast");

  const subscribersEl = $("subscribers");
  const channelViewsEl = $("channel_views");
  const numVideosEl = $("num_videos");
  const channelAgeEl = $("channel_age_days");
  const avgViewsEl = $("avg_views_hist");
  const avgLikesEl = $("avg_likes");
  const avgCommentsEl = $("avg_comments");
  const metricLvrEl = $("metric-lvr");
  const metricLvrRateEl = $("metric-lvr-rate");
  const metricCvrEl = $("metric-cvr");
  const metricCvrRateEl = $("metric-cvr-rate");

  const titleEl = $("video-title");
  const descEl = $("video-description");
  const tagsEl = $("video-tags");
  const titleCharBadgeEl = $("title-char-badge");
  const titleCharBarEl = $("title-char-bar");
  const liveTagChipsEl = $("live-tag-chips");

  const categoryEl = $("category");
  const durationMinEl = $("duration-min");
  const durationValEl = $("duration-val");
  const uploadDayEl = $("upload-day");
  const uploadHourEl = $("upload-hour");
  const uploadHourValEl = $("upload-hour-val");
  const slotPeakBadgeEl = $("slot-peak-badge");

  const brightnessEl = $("brightness-score");
  const brightnessValEl = $("brightness-val");
  const brightnessSwatchEl = $("brightness-swatch");
  const hasFaceEl = $("has-face");
  const hasTextEl = $("has-text-thumbnail");
  const isTrendingEl = $("is-trending");
  const isSeasonalEl = $("is-seasonal");

  // YouTube mockup & SEO elements
  const ytThumbBgEl = document.querySelector(".yt-thumb-bg");
  const ytThumbFaceEl = $("yt-thumb-face");
  const ytThumbTextEl = $("yt-thumb-text");
  const ytThumbDurEl = $("yt-thumb-duration");
  const ytPreviewTitleEl = $("yt-preview-title");
  const ytPreviewSubEl = $("yt-preview-sub");
  const seoOverallBadgeEl = $("seo-overall-badge");
  const seoTitleValEl = $("seo-title-val");
  const seoTitlePillEl = $("seo-title-pill");
  const seoTagsValEl = $("seo-tags-val");
  const seoTagsPillEl = $("seo-tags-pill");
  const seoKwmValEl = $("seo-kwm-val");
  const seoKwmPillEl = $("seo-kwm-pill");
  const seoPowerWordsEl = $("seo-power-words");

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function showToast(msg) {
    toastEl.textContent = msg;
    toastEl.classList.remove("hidden");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toastEl.classList.add("hidden"), 2400);
  }

  function showAlert(msg, isError) {
    alertBannerEl.textContent = msg;
    alertBannerEl.classList.remove("hidden", "alert-error");
    if (isError) alertBannerEl.classList.add("alert-error");
  }

  function hideAlert() {
    alertBannerEl.classList.add("hidden");
  }

  function setEngineStatus(state, label) {
    const dotCls =
      state === "ready"
        ? "engine-dot-ready"
        : state === "error"
          ? "engine-dot-error"
          : "engine-dot-loading";
    engineStatusEl.innerHTML = `<span class="engine-dot ${dotCls}"></span><span>${escapeHtml(label)}</span>`;
  }

  function formatCompactNumber(num) {
    const n = Number(num) || 0;
    if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(1).replace(/\.0$/, "")}M`;
    if (n >= 1_000) return `${(n / 1_000).toFixed(1).replace(/\.0$/, "")}K`;
    return String(n);
  }

  function extractThumbHook(title) {
    const words = String(title || "")
      .replace(/[—–\-:|]/g, " ")
      .trim()
      .split(/\s+/)
      .filter(Boolean);
    if (words.length === 0) return "WATCH NOW";
    return words.slice(0, 4).join(" ").toUpperCase();
  }

  // ── Live Input Sync & Previews ──────────────────────────────────────────────
  function updateSidebarRatios() {
    const avgViews = Math.max(Number(avgViewsEl.value) || 0, 1);
    const avgLikes = Math.max(Number(avgLikesEl.value) || 0, 0);
    const avgComments = Math.max(Number(avgCommentsEl.value) || 0, 0);

    const lvr = avgLikes / avgViews;
    const cvr = avgComments / avgViews;

    metricLvrEl.textContent = lvr.toFixed(4);
    metricLvrRateEl.textContent = `${(lvr * 100).toFixed(2)}% rate`;
    metricCvrEl.textContent = cvr.toFixed(4);
    metricCvrRateEl.textContent = `${(cvr * 100).toFixed(2)}% rate`;
  }

  function updateYouTubeMockup() {
    const brightness = Number(brightnessEl.value);
    const durMin = Number(durationMinEl.value);
    const hour = Number(uploadHourEl.value);
    const dayShort = uploadDayEl.value.slice(0, 3);
    const subs = formatCompactNumber(subscribersEl.value || 0);
    const rawTitle = titleEl.value.trim();
    const title = rawTitle || "Your video title will appear here";

    // Brightness swatch & thumbnail luminance
    const rgbVal = Math.round(brightness * 255);
    brightnessValEl.textContent = brightness.toFixed(2);
    brightnessSwatchEl.style.backgroundColor = `rgb(${rgbVal}, ${rgbVal}, ${rgbVal})`;
    ytThumbBgEl.style.filter = `brightness(${(0.45 + brightness * 0.95).toFixed(2)})`;

    ytThumbFaceEl.classList.toggle("hidden", !hasFaceEl.checked);
    ytThumbTextEl.classList.toggle("hidden", !hasTextEl.checked);
    ytThumbTextEl.textContent = rawTitle ? extractThumbHook(rawTitle) : "THUMBNAIL TEXT";
    ytThumbDurEl.textContent = `${durMin}:00`;

    ytPreviewTitleEl.textContent = title;
    ytPreviewTitleEl.style.color = rawTitle ? "var(--text-primary)" : "var(--text-muted)";
    ytPreviewSubEl.textContent = `Your Channel · ${subs} subs · ${categoryEl.value} · ${dayShort} ${String(hour).padStart(2, "0")}:00`;
  }

  function updateTimingControls() {
    const durMin = Number(durationMinEl.value);
    const hour = Number(uploadHourEl.value);
    const isPeak = hour >= 14 && hour <= 20;

    durationValEl.textContent = `${durMin} min`;
    uploadHourValEl.textContent = `${String(hour).padStart(2, "0")}:00`;

    slotPeakBadgeEl.textContent = isPeak ? "Peak Window" : "Off-Peak Slot";
    slotPeakBadgeEl.className = `head-pill ${isPeak ? "head-pill-good" : "head-pill-warn"}`;
  }

  function setStatusPill(el, isGood) {
    el.textContent = isGood ? "Good" : "Needs work";
    el.className = `status-pill ${isGood ? "status-good" : "status-warn"}`;
  }

  function updateLiveSeo() {
    const title = titleEl.value;
    const tagsRaw = tagsEl.value;
    const tlen = title.length;
    const parsedTags = tagsRaw
      .split(",")
      .map((t) => t.trim())
      .filter(Boolean);
    const ntags = parsedTags.length;
    const kwm = window.YVSP.keywordMatchScore(title, tagsRaw);

    // Title char meter
    const titleGood = tlen >= 40 && tlen <= 80;
    const pctFill = Math.min((tlen / 80) * 100, 100);
    titleCharBarEl.style.width = `${pctFill}%`;
    titleCharBarEl.style.backgroundColor = titleGood
      ? "var(--accent-good)"
      : tlen > 90
        ? "var(--accent-primary)"
        : "var(--accent-warn)";
    titleCharBadgeEl.textContent = `${tlen} / 60 optimal`;
    titleCharBadgeEl.className = `head-pill ${titleGood ? "head-pill-good" : "head-pill-warn"}`;

    // Parsed tag chips preview
    liveTagChipsEl.innerHTML = parsedTags
      .slice(0, 14)
      .map((tag) => `<span class="mini-tag">#${escapeHtml(tag)}</span>`)
      .join("");

    // SEO metric rows
    const tagsGood = ntags >= 10;
    const kwmGood = kwm >= 0.4;

    seoTitleValEl.textContent = `${tlen} / 60 chars`;
    setStatusPill(seoTitlePillEl, titleGood);

    seoTagsValEl.textContent = `${ntags} tags`;
    setStatusPill(seoTagsPillEl, tagsGood);

    seoKwmValEl.textContent = `${Math.round(kwm * 100)}%`;
    setStatusPill(seoKwmPillEl, kwmGood);

    // Overall SEO Health score (0-100)
    const titlePts = tlen === 0 ? 0 : titleGood ? 35 : tlen >= 25 ? 20 : 8;
    const tagPts = tagsGood ? 35 : Math.min(ntags * 3.5, 35);
    const kwmPts = Math.min((kwm / 0.5) * 30, 30);
    const seoScore = Math.round(titlePts + tagPts + kwmPts);
    seoOverallBadgeEl.textContent = `SEO: ${seoScore}%`;
    seoOverallBadgeEl.className = `head-pill ${seoScore >= 75 ? "head-pill-good" : "head-pill-warn"}`;

    // Power words chips
    const titleLower = title.toLowerCase();
    seoPowerWordsEl.innerHTML = HIGH_POWER_WORDS.slice(0, 7)
      .map((pw) => {
        const active = titleLower.includes(pw.toLowerCase());
        const cls = active ? "pw-chip pw-chip-active" : "pw-chip pw-chip-idle";
        const icon = active ? "✓" : "+";
        return `<button type="button" class="${cls}" data-pw="${escapeHtml(pw)}" ${active ? "disabled" : ""}>${icon} ${escapeHtml(pw)}</button>`;
      })
      .join("");

    seoPowerWordsEl.querySelectorAll("button[data-pw]:not(:disabled)").forEach((btn) => {
      btn.addEventListener("click", () => appendPowerWord(btn.dataset.pw));
    });
  }

  function appendPowerWord(word) {
    const current = titleEl.value.trim();
    if (!current.toLowerCase().includes(word.toLowerCase())) {
      const formatted = word.replace(/\b\w/g, (c) => c.toUpperCase());
      titleEl.value = current ? `${current} — ${formatted}` : formatted;
      onAnyInputChange();
      showToast(`Added "${formatted}" to video title`);
    }
  }

  function appendTag(tag) {
    const existing = tagsEl.value
      .split(",")
      .map((t) => t.trim())
      .filter(Boolean);
    if (!existing.some((t) => t.toLowerCase() === tag.toLowerCase())) {
      existing.push(tag);
      tagsEl.value = existing.join(", ");
      onAnyInputChange();
      showToast(`Added "${tag}" to tags`);
    }
  }

  // ── Upload Day Pill Sync ────────────────────────────────────────────────────
  const dayPillBtns = Array.from(document.querySelectorAll(".day-pill"));
  function setUploadDay(dayName) {
    uploadDayEl.value = dayName;
    dayPillBtns.forEach((b) => b.classList.toggle("active", b.dataset.day === dayName));
  }
  dayPillBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      setUploadDay(btn.dataset.day);
      onAnyInputChange();
    });
  });

  // ── Presets ─────────────────────────────────────────────────────────────────
  const presetBtns = Array.from(document.querySelectorAll(".preset-btn"));
  function applyPreset(key) {
    const p = PRESETS[key];
    if (!p) return;

    presetBtns.forEach((b) => b.classList.toggle("active", b.dataset.preset === key));

    titleEl.value = p.title;
    descEl.value = p.description;
    tagsEl.value = p.tags;
    categoryEl.value = p.category;
    durationMinEl.value = p.durationMin;
    setUploadDay(p.uploadDay);
    uploadHourEl.value = p.uploadHour;
    brightnessEl.value = p.brightness;
    hasFaceEl.checked = p.hasFace;
    hasTextEl.checked = p.hasText;
    isTrendingEl.checked = p.isTrending;
    isSeasonalEl.checked = p.isSeasonal;
    subscribersEl.value = p.subscribers;
    channelViewsEl.value = p.channelViews;
    numVideosEl.value = p.numVideos;
    channelAgeEl.value = p.channelAgeDays;
    avgViewsEl.value = p.avgViewsHist;
    avgLikesEl.value = p.avgLikes;
    avgCommentsEl.value = p.avgComments;

    refreshAllPreviews();
    hideAlert();
    resultsSectionEl.classList.add("hidden");
    showToast("Preset loaded — click Predict Video Performance to run");
  }

  presetBtns.forEach((btn) => {
    btn.addEventListener("click", () => applyPreset(btn.dataset.preset));
  });

  // ── Results Rendering ───────────────────────────────────────────────────────
  function animateCounter(el, target, decimals, suffix = "", durationMs = 520) {
    const start = performance.now();
    const tick = (now) => {
      const progress = Math.min((now - start) / durationMs, 1);
      const eased = 1 - Math.pow(1 - progress, 3);
      const val = target * eased;
      el.textContent = `${val.toFixed(decimals)}${suffix}`;
      if (progress < 1) requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }

  function renderProbabilities(rfProba) {
    const rows = [
      { label: "High", color: "var(--accent-good)" },
      { label: "Medium", color: "var(--accent-warn)" },
      { label: "Low", color: "var(--accent-primary)" },
    ];

    $("prob-chart").innerHTML = rows
      .map(({ label, color }) => {
        const pct = (rfProba[label] || 0) * 100;
        return `
          <div class="prob-row">
            <div class="prob-row-top">
              <span>${label}</span>
              <span class="prob-pct">${pct.toFixed(1)}%</span>
            </div>
            <div class="bar-track">
              <div class="bar-fill" data-target-width="${pct.toFixed(2)}%" style="width: 0%; background: ${color};"></div>
            </div>
          </div>
        `;
      })
      .join("");

    requestAnimationFrame(() => {
      requestAnimationFrame(() => {
        document.querySelectorAll("#prob-chart .bar-fill").forEach((bar) => {
          bar.style.width = bar.dataset.targetWidth;
        });
      });
    });
  }

  function classifyFeatureGroup(feature) {
    if (feature.includes("word:")) return "nlp";
    if (["subscribers", "channel", "avg", "ratio"].some((k) => feature.includes(k))) return "channel";
    return "seo";
  }

  function renderFeatureImportances(items) {
    const container = $("fi-chart");
    const filtered =
      activeFiFilter === "all"
        ? items
        : items.filter((d) => classifyFeatureGroup(d.feature) === activeFiFilter);

    if (!filtered || filtered.length === 0) {
      container.innerHTML = `<p class="suggest-sub" style="margin:0;">No top features in this category.</p>`;
      return;
    }

    const maxImp = Math.max(...items.map((d) => d.importance), 1e-6);

    container.innerHTML = filtered
      .map(({ feature, importance }) => {
        const widthPct = (importance / maxImp) * 100;
        const group = classifyFeatureGroup(feature);
        const color =
          group === "nlp"
            ? "var(--accent-primary)"
            : group === "channel"
              ? "var(--accent-channel)"
              : "var(--accent-warn)";
        return `
          <div class="fi-row">
            <span class="fi-name" title="${escapeHtml(feature)}">${escapeHtml(feature)}</span>
            <div class="fi-track">
              <div class="fi-fill" data-target-width="${widthPct.toFixed(2)}%" style="width: 0%; background: ${color};"></div>
            </div>
            <span class="fi-val">${importance.toFixed(3)}</span>
          </div>
        `;
      })
      .join("");

    requestAnimationFrame(() => {
      requestAnimationFrame(() => {
        container.querySelectorAll(".fi-fill").forEach((bar) => {
          bar.style.width = bar.dataset.targetWidth;
        });
      });
    });
  }

  document.querySelectorAll(".fi-filter-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      activeFiFilter = btn.dataset.fiFilter;
      document.querySelectorAll(".fi-filter-btn").forEach((b) => b.classList.toggle("active", b === btn));
      renderFeatureImportances(lastFeatureImportances);
    });
  });

  function buildInsights(inputs, rfPred) {
    const rows = [];
    const add = (isStrength, msg) => rows.push({ isStrength, msg });

    const title = inputs.title;
    const tagsRaw = inputs.tags;
    const ntagsComputed = tagsRaw.split(",").filter((t) => t.trim()).length;
    const kwmComputed = window.YVSP.keywordMatchScore(title, tagsRaw);

    if (rfPred === "High") {
      add(true, "Your video shows strong signals for HIGH performance.");
    } else if (rfPred === "Medium") {
      add(false, "Predicted MEDIUM performance. Small optimisations below could push it to High.");
    } else {
      add(false, "Predicted LOW performance. Review the recommendations below carefully.");
    }

    if (title.length < 35) {
      add(false, "Title is too short (<35 chars). Aim for 50–70 characters to improve CTR.");
    } else if (title.length > 90) {
      add(false, "Title is very long (>90 chars). YouTube truncates long titles in search results.");
    } else {
      add(true, `Title length (${title.length} chars) is in the ideal range.`);
    }

    if (ntagsComputed < 5) {
      add(false, "Very few tags. Add at least 10–15 targeted tags for better discoverability.");
    } else if (ntagsComputed < 10) {
      add(false, `Only ${ntagsComputed} tags. Adding a few more relevant tags would help SEO.`);
    } else {
      add(true, `Good tag count (${ntagsComputed} tags).`);
    }

    if (kwmComputed < 0.2) {
      add(false, "Keyword alignment is very low. Your tags don't reflect your title keywords.");
    } else if (kwmComputed < 0.4) {
      add(false, "Keyword alignment could be improved. Mirror key title words in your tags.");
    } else {
      add(true, `Keyword match score (${Math.round(kwmComputed * 100)}%) is strong.`);
    }

    if (!inputs.has_face) {
      add(false, "No human face in thumbnail. Thumbnails with faces can boost CTR by ~35%.");
    } else {
      add(true, "Human face detected in thumbnail. Great for CTR.");
    }

    if (!inputs.has_text_thumbnail) {
      add(false, "Consider adding bold text to your thumbnail to clarify the video's value.");
    }

    const hr = String(inputs.upload_hour).padStart(2, "0");
    if (!(inputs.upload_hour >= 14 && inputs.upload_hour <= 20)) {
      add(false, `Upload hour (${hr}:00) is outside peak time. 2 PM–8 PM gets ~15% more initial views.`);
    } else {
      add(true, `Upload hour (${hr}:00) is within peak engagement time.`);
    }

    if (inputs.upload_day === "Monday" || inputs.upload_day === "Tuesday") {
      add(false, "Monday/Tuesday uploads can underperform. Wed–Sat are typically stronger days.");
    } else {
      add(true, `${inputs.upload_day} is a good upload day.`);
    }

    if (!inputs.is_trending) {
      add(false, "Your video is not tied to a trending topic. Riding trends can multiply views 2–4x.");
    }

    if (inputs.subscribers < 1000) {
      add(false, "Small channel detected. Prioritise SEO and trending topics to maximise organic reach.");
    } else if (inputs.subscribers > 100000) {
      add(true, "Large channel — your subscriber base gives this video a strong launch boost.");
    }

    const lvrVal = inputs.avg_likes / Math.max(inputs.avg_views_hist, 1);
    if (lvrVal < 0.02) {
      add(false, "Historical like-to-view ratio is low. Use a clear call-to-action to drive likes.");
    }

    // Sort strengths first, then tips
    rows.sort((a, b) => Number(b.isStrength) - Number(a.isStrength));
    const strengthsCount = rows.filter((r) => r.isStrength).length;
    const tipsCount = rows.length - strengthsCount;

    $("insights-counts").innerHTML = `
      <span class="status-pill status-good">${strengthsCount} Strengths</span>
      <span class="status-pill status-warn">${tipsCount} Tips</span>
    `;

    $("insights-list").innerHTML = rows
      .map(({ isStrength, msg }, idx) => {
        const rowCls = isStrength ? "insight-good" : "insight-warn";
        const badgeCls = isStrength ? "badge-good" : "badge-warn";
        const badgeText = isStrength ? "Strength" : "Tip";
        const delayMs = Math.min(idx * 35, 320);
        return `
          <div class="insight-row ${rowCls}" style="animation-delay: ${delayMs}ms;">
            <span class="insight-badge ${badgeCls}">${badgeText}</span>
            <span>${escapeHtml(msg)}</span>
          </div>
        `;
      })
      .join("");
  }

  function renderSuggestions(title, tagsRaw) {
    const titleLower = title.toLowerCase();
    const missingPw = HIGH_POWER_WORDS.filter((pw) => !titleLower.includes(pw.toLowerCase()));
    const pwSubEl = $("pw-suggest-sub");
    const pwPillsEl = $("pw-suggest-pills");

    if (missingPw.length > 0) {
      pwSubEl.classList.remove("hidden");
      pwPillsEl.innerHTML = missingPw
        .slice(0, 6)
        .map(
          (pw) =>
            `<button type="button" class="tag-pill" data-add-pw="${escapeHtml(pw)}"><span class="tag-pill-plus">+</span>${escapeHtml(pw)}</button>`
        )
        .join("");
      pwPillsEl.querySelectorAll("button[data-add-pw]").forEach((btn) => {
        btn.addEventListener("click", () => appendPowerWord(btn.dataset.addPw));
      });
    } else {
      pwSubEl.classList.add("hidden");
      pwPillsEl.innerHTML = `<span class="suggest-complete">✓ Your title already contains several high-performing keywords.</span>`;
    }

    const currentTags = new Set(
      tagsRaw
        .split(",")
        .map((t) => t.trim().toLowerCase())
        .filter(Boolean)
    );
    const missingTags = RECOMMENDED_TAGS.filter((t) => !currentTags.has(t));
    const tagSubEl = $("tag-suggest-sub");
    const tagPillsEl = $("tag-suggest-pills");

    if (missingTags.length > 0) {
      tagSubEl.classList.remove("hidden");
      tagPillsEl.innerHTML = missingTags
        .slice(0, 10)
        .map(
          (tag) =>
            `<button type="button" class="tag-pill" data-add-tag="${escapeHtml(tag)}"><span class="tag-pill-plus">+</span>${escapeHtml(tag)}</button>`
        )
        .join("");
      tagPillsEl.querySelectorAll("button[data-add-tag]").forEach((btn) => {
        btn.addEventListener("click", () => appendTag(btn.dataset.addTag));
      });
    } else {
      tagSubEl.classList.add("hidden");
      tagPillsEl.innerHTML = `<span class="suggest-complete">✓ Your tags already cover the most recommended keywords.</span>`;
    }
  }

  function collectInputs() {
    return {
      title: titleEl.value,
      description: descEl.value,
      tags: tagsEl.value,
      duration: Number(durationMinEl.value) * 60,
      category: categoryEl.value,
      upload_hour: Number(uploadHourEl.value),
      upload_day: uploadDayEl.value,
      subscribers: Number(subscribersEl.value) || 0,
      channel_views: Number(channelViewsEl.value) || 0,
      num_videos: Math.max(Number(numVideosEl.value) || 1, 1),
      channel_age_days: Math.max(Number(channelAgeEl.value) || 1, 1),
      avg_likes: Number(avgLikesEl.value) || 0,
      avg_comments: Number(avgCommentsEl.value) || 0,
      avg_views_hist: Number(avgViewsEl.value) || 0,
      brightness_score: Number(brightnessEl.value),
      has_face: hasFaceEl.checked ? 1 : 0,
      has_text_thumbnail: hasTextEl.checked ? 1 : 0,
      is_trending: isTrendingEl.checked ? 1 : 0,
      is_seasonal: isSeasonalEl.checked ? 1 : 0,
    };
  }

  function runPrediction(shouldScroll = false) {
    hideAlert();
    if (!mlEngine) {
      showAlert("Model weights are unavailable. Please check model/model_weights.js.", true);
      return;
    }

    const inputs = collectInputs();
    if (!inputs.title.trim()) {
      showAlert("Please enter a video title before predicting.", false);
      titleEl.focus();
      return;
    }

    const result = mlEngine.predictAll(inputs);
    const rfPred = result.rf.label;
    const rfConf = (result.rf.proba[rfPred] || 0) * 100;
    const lrPred = result.lr.label;
    const lrConf = (result.lr.proba[lrPred] || 0) * 100;
    const meta = CLASS_META[rfPred];

    // Reveal and animate results section
    resultsSectionEl.classList.remove("hidden", "is-animating");
    void resultsSectionEl.offsetWidth;
    resultsSectionEl.classList.add("is-animating");

    // Update radial SVG gauge with animated stroke + counter
    const circumference = 2 * Math.PI * 34;
    const arcEl = $("gauge-arc");
    arcEl.style.stroke = meta.color;
    arcEl.style.strokeDashoffset = String(circumference);
    requestAnimationFrame(() => {
      requestAnimationFrame(() => {
        arcEl.style.strokeDashoffset = String(circumference * (1 - rfConf / 100));
      });
    });
    animateCounter($("gauge-pct"), rfConf, 0, "%", 520);

    const tierEl = $("kpi-tier");
    tierEl.textContent = `${rfPred} Performance`;
    tierEl.className = `kpi-value ${meta.cls}`;
    $("kpi-tier-note").textContent = meta.note;
    $("kpi-reach").textContent = meta.range;

    // Reach bracket highlighter
    $("bracket-low").className = `bracket-seg ${rfPred === "Low" ? "active-low" : ""}`;
    $("bracket-med").className = `bracket-seg ${rfPred === "Medium" ? "active-med" : ""}`;
    $("bracket-high").className = `bracket-seg ${rfPred === "High" ? "active-high" : ""}`;

    // Consensus card
    const agree = rfPred === lrPred;
    const consensusEl = $("consensus-badge");
    consensusEl.textContent = agree ? "Models Agree" : "Divergent";
    consensusEl.className = `status-pill ${agree ? "status-good" : "status-warn"}`;
    $("kpi-rf-conf").innerHTML = `<span id="rf-conf-num">0.0%</span> <span style="font-size:0.84rem;font-weight:600;color:var(--text-muted);">RF</span>`;
    animateCounter($("rf-conf-num"), rfConf, 1, "%", 520);
    $("kpi-lr-conf").innerHTML = `LR baseline: <strong>${escapeHtml(lrPred)} (${lrConf.toFixed(1)}%)</strong>`;

    const updatedTagEl = $("last-updated-tag");
    updatedTagEl.textContent = `Updated ${new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" })}`;
    updatedTagEl.className = "head-pill head-pill-good";

    lastFeatureImportances = result.featureImportances || [];
    renderProbabilities(result.rf.proba);
    renderFeatureImportances(lastFeatureImportances);
    buildInsights(inputs, rfPred);
    renderSuggestions(inputs.title, inputs.tags);

    if (shouldScroll) {
      resultsSectionEl.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  }

  function refreshAllPreviews() {
    updateSidebarRatios();
    updateTimingControls();
    updateLiveSeo();
    updateYouTubeMockup();
  }

  function onAnyInputChange() {
    refreshAllPreviews();
    if (!resultsSectionEl.classList.contains("hidden")) {
      const updatedTagEl = $("last-updated-tag");
      updatedTagEl.textContent = "Inputs changed — click Predict to update";
      updatedTagEl.className = "head-pill head-pill-warn";
    }
  }

  [
    titleEl, descEl, tagsEl, categoryEl, durationMinEl, uploadHourEl,
    brightnessEl, hasFaceEl, hasTextEl, isTrendingEl, isSeasonalEl,
    subscribersEl, channelViewsEl, numVideosEl, channelAgeEl,
    avgViewsEl, avgLikesEl, avgCommentsEl,
  ].forEach((el) => {
    const evt = el.tagName === "SELECT" || el.type === "checkbox" ? "change" : "input";
    el.addEventListener(evt, onAnyInputChange);
  });

  predictBtn.addEventListener("click", () => runPrediction(true));

  document.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      runPrediction(true);
    }
  });

  // ── Bootstrap ───────────────────────────────────────────────────────────────
  async function init() {
    refreshAllPreviews();
    predictBtn.disabled = true;

    try {
      let weights = window.__YVSP_WEIGHTS__;
      if (!weights) {
        const response = await fetch("model/model_weights.json");
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        weights = await response.json();
      }
      mlEngine = new window.YVSP.BrowserMLEngine(weights);
      setEngineStatus("ready", "ML Ready · 300 Trees");
      predictBtn.disabled = false;
    } catch (err) {
      setEngineStatus("error", "Model unavailable");
      showAlert(
        "Could not load ML weights (model/model_weights.js or model/model_weights.json).",
        true
      );
      console.error("Failed to initialize ML engine:", err);
    }
  }

  init();
})();
