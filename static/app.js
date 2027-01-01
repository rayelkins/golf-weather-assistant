(() => {
  "use strict";

  const state = {
    courses: [],
    coursesById: new Map(),
    selectedIds: new Set(),
    selectedSortIds: new Set(),
    maxCourses: 3,
    favorites: { configured: false, course_ids: [], error: null },
    favoritesEditorOpen: false,
    favoritesDraftIds: new Set(),
    favoritesOpenIds: new Set(),
    favoritesBusy: false,
    favoritesEditError: "",
    busy: false,
    askBusy: false,
    savedBusy: false,
    savedRound: null,
    savedRoundError: null,
    hasScorecard: false,
    lastSearchKey: "",
    pendingConfirm: null,
  };

  const form = document.getElementById("forecast-form");
  const askForm = document.getElementById("ask-form");
  const askPromptEl = document.getElementById("ask-prompt");
  const askCharCountEl = document.getElementById("ask-char-count");
  const askStatusEl = document.getElementById("ask-status");
  const askErrorEl = document.getElementById("ask-error");
  const askBtn = document.getElementById("ask-btn");
  const resultsLoadingEl = document.getElementById("results-loading");
  const resultsStaleNoteEl = document.getElementById("results-stale-note");
  const resultsChangedNoteEl = document.getElementById("results-changed-note");
  const courseListEl = document.getElementById("course-list");
  const courseFilterEl = document.getElementById("course-filter");
  const selectionCountEl = document.getElementById("selection-count");
  const selectionLimitHintEl = document.getElementById("selection-limit-hint");
  const manualSectionEl = document.getElementById("manual-courses-section");
  const favoritesNoticeEl = document.getElementById("favorites-notice");
  const favoritesSummaryEl = document.getElementById("favorites-summary");
  const favoritesControlsEl = document.getElementById("favorites-controls");
  const manageFavoritesBtn = document.getElementById("manage-favorites-btn");
  const favoritesEditorEl = document.getElementById("favorites-editor");
  const favoritesFilterEl = document.getElementById("favorites-filter");
  const favoritesDraftCountEl = document.getElementById("favorites-draft-count");
  const favoritesLimitHintEl = document.getElementById("favorites-limit-hint");
  const favoritesCourseListEl = document.getElementById("favorites-course-list");
  const favoritesEditErrorEl = document.getElementById("favorites-edit-error");
  const favoritesSaveBtn = document.getElementById("favorites-save-btn");
  const favoritesCancelBtn = document.getElementById("favorites-cancel-btn");
  const roundDateEl = document.getElementById("round-date");
  const finishByEl = document.getElementById("finish-by");
  const formErrorEl = document.getElementById("form-error");
  const submitBtn = document.getElementById("submit-btn");
  const resultsContentEl = document.getElementById("results-content");
  const defaultsNoteEl = document.getElementById("defaults-note");
  const savedRoundContentEl = document.getElementById("saved-round-content");
  const savedRoundConfirmEl = document.getElementById("saved-round-confirm");
  const savedRoundFeedbackEl = document.getElementById("saved-round-feedback");

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function clearNode(node) {
    while (node.firstChild) node.removeChild(node.firstChild);
  }

  function getSelectionMode() {
    const checked = form.querySelector('input[name="selection_mode"]:checked');
    return checked ? checked.value : "courses";
  }

  function getHoles() {
    const checked = form.querySelector('input[name="holes"]:checked');
    return checked ? Number(checked.value) : 18;
  }

  function createStatusContent(icon, text) {
    const frag = document.createDocumentFragment();
    if (icon) {
      const iconEl = el("span", "status-icon", icon);
      iconEl.setAttribute("aria-hidden", "true");
      frag.appendChild(iconEl);
    }
    frag.appendChild(document.createTextNode(text));
    return frag;
  }

  function makeStatusBanner(className, icon, text, isLive) {
    const banner = el("div", className);
    if (isLive) banner.setAttribute("role", "status");
    banner.appendChild(createStatusContent(icon, text));
    return banner;
  }

  function setDefaultDate() {
    const now = new Date();
    const y = now.getFullYear();
    const m = String(now.getMonth() + 1).padStart(2, "0");
    const d = String(now.getDate()).padStart(2, "0");
    const today = `${y}-${m}-${d}`;
    roundDateEl.min = today;
    roundDateEl.value = today;
  }

  function updateAskCharCount() {
    if (!askCharCountEl) return;
    const len = (askPromptEl.value || "").length;
    const max = Number(askPromptEl.getAttribute && askPromptEl.getAttribute("maxlength")) || 500;
    askCharCountEl.textContent = `${len} / ${max}`;
    if (askCharCountEl.classList && typeof askCharCountEl.classList.toggle === "function") {
      askCharCountEl.classList.toggle("near-limit", len >= 450);
    }
  }

  function showFormError(message) {
    if (!message) {
      formErrorEl.hidden = true;
      formErrorEl.textContent = "";
      return;
    }
    formErrorEl.hidden = false;
    formErrorEl.textContent = message;
  }

  function showAskError(message) {
    if (!message) {
      askErrorEl.hidden = true;
      askErrorEl.textContent = "";
      return;
    }
    askErrorEl.hidden = false;
    askErrorEl.textContent = message;
  }

  function showAskStatus(title, bodyText) {
    if (!title && !bodyText) {
      askStatusEl.hidden = true;
      clearNode(askStatusEl);
      return;
    }
    clearNode(askStatusEl);
    if (title) {
      askStatusEl.appendChild(el("span", "ask-status-title", title));
    }
    if (bodyText) {
      askStatusEl.appendChild(el("p", "reply-text", bodyText));
    }
    askStatusEl.hidden = false;
  }

  function setStaleNote(visible, message) {
    if (message) {
      resultsStaleNoteEl.textContent = message;
    } else if (visible) {
      resultsStaleNoteEl.textContent =
        "Showing the last successful forecast check (not an answer to your latest question).";
    }
    resultsStaleNoteEl.hidden = !(visible && state.hasScorecard);
  }

  function clearInvalidFields() {
    roundDateEl.removeAttribute("aria-invalid");
    finishByEl.removeAttribute("aria-invalid");
    courseFilterEl.removeAttribute("aria-invalid");
  }

  function markFieldInvalid(inputEl) {
    if (!inputEl) return;
    inputEl.setAttribute("aria-invalid", "true");
    if (typeof inputEl.focus === "function") {
      inputEl.focus();
    }
  }

  function detectInvalidFieldFromError(errorMsg) {
    const msg = String(errorMsg || "").toLowerCase();
    if (msg.includes("finish_by") || msg.includes("finish-by") || msg.includes("finish by") || msg.includes("cutoff")) {
      return finishByEl;
    }
    if (msg.includes("date")) {
      return roundDateEl;
    }
    if (msg.includes("select 1 to 3 courses") || msg.includes("course")) {
      return courseFilterEl;
    }
    return null;
  }

  function currentSearchKey() {
    const mode = getSelectionMode();
    const courseIds =
      mode === "favorites"
        ? (state.favorites.configured && Array.isArray(state.favorites.course_ids)
            ? state.favorites.course_ids.slice().sort()
            : [])
        : Array.from(state.selectedIds).sort();
    return JSON.stringify({
      mode,
      courses: courseIds,
      date: roundDateEl.value.trim(),
      holes: getHoles(),
      finish_by: finishByEl.value.trim(),
    });
  }

  function syncSearchChangedNote() {
    resultsChangedNoteEl.hidden = !(
      state.hasScorecard &&
      state.lastSearchKey &&
      currentSearchKey() !== state.lastSearchKey
    );
  }

  function updateSubmitLabel() {
    if (state.busy) return;
    submitBtn.textContent = "Find playing windows";
  }

  function syncSubmitButtonState() {
    if (state.busy) {
      submitBtn.disabled = true;
      return;
    }
    const editingFavorites = getSelectionMode() === "favorites" && state.favoritesEditorOpen;
    submitBtn.disabled = editingFavorites;
    updateSubmitLabel();
  }

  function syncCourseCheckboxesInPlace(listEl, selectedSet, busy) {
    const atLimit = selectedSet.size >= state.maxCourses;
    const inputs = listEl.querySelectorAll('input[type="checkbox"]');
    for (const cb of inputs) {
      const checked = selectedSet.has(cb.value);
      cb.checked = checked;
      cb.disabled = busy || (!checked && atLimit);
      const label = cb.parentNode;
      if (label && label.classList && typeof label.classList.toggle === "function") {
        label.classList.toggle("is-disabled", cb.disabled);
      }
    }
  }

  function updateSelectionCount() {
    selectionCountEl.textContent = `${state.selectedIds.size} / ${state.maxCourses} selected`;
    if (selectionLimitHintEl) {
      selectionLimitHintEl.hidden = state.selectedIds.size < state.maxCourses;
    }
    syncSubmitButtonState();
  }

  function showFavoritesEditError(message) {
    state.favoritesEditError = message || "";
    if (!state.favoritesEditError) {
      favoritesEditErrorEl.hidden = true;
      favoritesEditErrorEl.textContent = "";
      return;
    }
    favoritesEditErrorEl.hidden = false;
    favoritesEditErrorEl.textContent = state.favoritesEditError;
  }

  function updateFavoritesDraftCount() {
    favoritesDraftCountEl.textContent = `${state.favoritesDraftIds.size} / ${state.maxCourses} selected`;
    if (favoritesLimitHintEl) {
      favoritesLimitHintEl.hidden = state.favoritesDraftIds.size < state.maxCourses;
    }
  }

  function syncFavoritesEditorButtons() {
    const emptyDraft = state.favoritesEditorOpen && state.favoritesDraftIds.size === 0;
    favoritesSaveBtn.disabled = state.favoritesBusy || emptyDraft;
    favoritesCancelBtn.disabled = state.favoritesBusy;
    manageFavoritesBtn.disabled = state.favoritesBusy;
    favoritesSaveBtn.textContent = state.favoritesBusy ? "Saving..." : "Save favorites";
    if (emptyDraft) {
      showFavoritesEditError("Choose 1–3 courses.");
    } else if (state.favoritesEditError === "Choose 1–3 courses.") {
      showFavoritesEditError("");
    }
  }

  function renderFavoritesCourseList() {
    const query = favoritesFilterEl.value.trim().toLowerCase();
    clearNode(favoritesCourseListEl);

    const filtered = state.courses
      .filter((course) => {
        if (!query) return true;
        return (
          course.name.toLowerCase().includes(query) ||
          course.location.toLowerCase().includes(query) ||
          course.id.toLowerCase().includes(query)
        );
      })
      .sort((a, b) => {
        const aSelected = state.favoritesOpenIds.has(a.id) ? 0 : 1;
        const bSelected = state.favoritesOpenIds.has(b.id) ? 0 : 1;
        return aSelected - bSelected;
      });

    if (filtered.length === 0) {
      favoritesCourseListEl.appendChild(el("p", "muted", "No courses match that filter."));
      return;
    }

    for (const course of filtered) {
      const label = el("label", "course-item");
      const checkbox = el("input");
      checkbox.type = "checkbox";
      checkbox.value = course.id;
      checkbox.checked = state.favoritesDraftIds.has(course.id);
      checkbox.disabled =
        state.favoritesBusy ||
        (!checkbox.checked && state.favoritesDraftIds.size >= state.maxCourses);
      if (checkbox.disabled) label.className = "course-item is-disabled";

      checkbox.addEventListener("change", () => {
        if (checkbox.checked) {
          if (state.favoritesDraftIds.size >= state.maxCourses) {
            checkbox.checked = false;
            return;
          }
          state.favoritesDraftIds.add(course.id);
        } else {
          state.favoritesDraftIds.delete(course.id);
        }
        showFavoritesEditError("");
        updateFavoritesDraftCount();
        syncFavoritesEditorButtons();
        syncCourseCheckboxesInPlace(
          favoritesCourseListEl,
          state.favoritesDraftIds,
          state.favoritesBusy
        );
      });

      const textWrap = el("span");
      textWrap.appendChild(el("span", "course-item-name", course.name));
      textWrap.appendChild(el("span", "course-item-meta", course.location));

      label.appendChild(checkbox);
      label.appendChild(textWrap);
      favoritesCourseListEl.appendChild(label);
    }
  }

  function openFavoritesEditor() {
    state.favoritesDraftIds = new Set(
      state.favorites.configured && Array.isArray(state.favorites.course_ids)
        ? state.favorites.course_ids.filter((id) => state.coursesById.has(id))
        : []
    );
    state.favoritesOpenIds = new Set(state.favoritesDraftIds);
    state.favoritesEditorOpen = true;
    favoritesFilterEl.value = "";
    showFavoritesEditError("");
    updateFavoritesDraftCount();
    renderFavoritesCourseList();
    renderFavoritesState();
  }

  function closeFavoritesEditor() {
    state.favoritesEditorOpen = false;
    state.favoritesDraftIds = new Set();
    showFavoritesEditError("");
    renderFavoritesState();
  }

  async function onSaveFavorites() {
    if (state.favoritesBusy) return;
    if (state.favoritesDraftIds.size === 0 || state.favoritesDraftIds.size > state.maxCourses) {
      showFavoritesEditError("Choose 1–3 courses.");
      return;
    }

    state.favoritesBusy = true;
    showFavoritesEditError("");
    syncFavoritesEditorButtons();
    renderFavoritesCourseList();
    try {
      const resp = await fetch("/api/favorites", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          course_ids: Array.from(state.favoritesDraftIds),
        }),
      });
      const data = await resp.json();
      if (!resp.ok) {
        showFavoritesEditError(
          data.error || "Could not save favorites. Your previous favorites were kept."
        );
        return;
      }
      state.favorites = {
        configured: Boolean(data.configured),
        course_ids: Array.isArray(data.course_ids) ? data.course_ids : [],
        error: null,
      };
      showFormError("");
      closeFavoritesEditor();
      syncSearchChangedNote();
    } catch {
      showFavoritesEditError(
        "Unable to reach the local server. Your previous favorites were kept."
      );
    } finally {
      state.favoritesBusy = false;
      syncFavoritesEditorButtons();
      if (state.favoritesEditorOpen) {
        renderFavoritesCourseList();
      }
    }
  }

  function renderFavoritesState() {
    const mode = getSelectionMode();
    if (mode === "favorites") {
      manualSectionEl.hidden = true;
      favoritesControlsEl.hidden = false;
      favoritesEditorEl.hidden = !state.favoritesEditorOpen;
      manageFavoritesBtn.hidden = state.favoritesEditorOpen;
      if (state.favorites.configured && state.favorites.course_ids.length > 0) {
        favoritesNoticeEl.hidden = true;
        favoritesSummaryEl.hidden = false;
        clearNode(favoritesSummaryEl);
        favoritesSummaryEl.appendChild(el("strong", "", "Saved favorite courses:"));
        const ul = el("ul");
        for (const id of state.favorites.course_ids) {
          const course = state.coursesById.get(id);
          ul.appendChild(el("li", "", course ? `${course.name} (${course.location})` : id));
        }
        favoritesSummaryEl.appendChild(ul);
      } else {
        favoritesSummaryEl.hidden = true;
        favoritesNoticeEl.hidden = false;
        favoritesNoticeEl.textContent =
          state.favorites.error ||
          "No favorites configured yet. Use Manage favorites below, or switch to Select courses.";
      }
      syncFavoritesEditorButtons();
    } else {
      manualSectionEl.hidden = false;
      favoritesSummaryEl.hidden = true;
      favoritesNoticeEl.hidden = true;
      favoritesControlsEl.hidden = true;
    }
    syncSubmitButtonState();
  }

  function renderCourseList() {
    const query = courseFilterEl.value.trim().toLowerCase();
    clearNode(courseListEl);

    const filtered = state.courses
      .filter((course) => {
        if (!query) return true;
        return (
          course.name.toLowerCase().includes(query) ||
          course.location.toLowerCase().includes(query) ||
          course.id.toLowerCase().includes(query)
        );
      })
      .sort((a, b) => {
        const aSelected = state.selectedSortIds.has(a.id) ? 0 : 1;
        const bSelected = state.selectedSortIds.has(b.id) ? 0 : 1;
        return aSelected - bSelected;
      });

    if (filtered.length === 0) {
      courseListEl.appendChild(el("p", "muted", "No courses match that filter."));
      return;
    }

    for (const course of filtered) {
      const label = el("label", "course-item");
      const checkbox = el("input");
      checkbox.type = "checkbox";
      checkbox.value = course.id;
      checkbox.checked = state.selectedIds.has(course.id);
      checkbox.disabled = !checkbox.checked && state.selectedIds.size >= state.maxCourses;
      if (checkbox.disabled) label.className = "course-item is-disabled";

      checkbox.addEventListener("change", () => {
        if (checkbox.checked) {
          if (state.selectedIds.size >= state.maxCourses) {
            checkbox.checked = false;
            return;
          }
          state.selectedIds.add(course.id);
        } else {
          state.selectedIds.delete(course.id);
        }
        showFormError("");
        courseFilterEl.removeAttribute("aria-invalid");
        updateSelectionCount();
        syncCourseCheckboxesInPlace(courseListEl, state.selectedIds, false);
        syncSearchChangedNote();
      });

      const textWrap = el("span");
      textWrap.appendChild(el("span", "course-item-name", course.name));
      textWrap.appendChild(el("span", "course-item-meta", course.location));

      label.appendChild(checkbox);
      label.appendChild(textWrap);
      courseListEl.appendChild(label);
    }
  }

  function formatNumber(value, decimals) {
    const num = Number(value);
    if (!Number.isFinite(num)) return "n/a";
    const fixed = num.toFixed(decimals);
    return fixed.includes(".") ? fixed.replace(/\.?0+$/, "") : fixed;
  }

  function formatFixed(value, decimals) {
    const num = Number(value);
    if (!Number.isFinite(num)) return "n/a";
    return num.toFixed(decimals);
  }

  function roundHalfToEven(num, decimals) {
    const factor = 10 ** decimals;
    const scaled = Math.abs(num) * factor;
    const floor = Math.floor(scaled);
    const diff = scaled - floor;
    const rounded =
      Math.abs(diff - 0.5) <= 1e-12
        ? (floor % 2 === 0 ? floor : floor + 1)
        : Math.round(scaled);
    return (num < 0 ? -rounded : rounded) / factor;
  }

  function formatHalfToEven(value, decimals) {
    const num = Number(value);
    if (!Number.isFinite(num)) return "n/a";
    const fixed = roundHalfToEven(num, decimals).toFixed(decimals);
    return fixed.includes(".") ? fixed.replace(/\.?0+$/, "") : fixed;
  }

  function formatHalfToEvenFixed(value, decimals) {
    const num = Number(value);
    if (!Number.isFinite(num)) return "n/a";
    return roundHalfToEven(num, decimals).toFixed(decimals);
  }

  const _dateFormatter =
    typeof Intl !== "undefined" && typeof Intl.DateTimeFormat === "function"
      ? new Intl.DateTimeFormat("en-US", {
          weekday: "short",
          month: "short",
          day: "numeric",
          year: "numeric",
        })
      : null;

  function formatDateLabel(isoDate) {
    if (typeof isoDate !== "string") return "";
    const match = isoDate.match(/^(\d{4})-(\d{2})-(\d{2})$/);
    if (!match || !_dateFormatter) return isoDate;
    const dt = new Date(Number(match[1]), Number(match[2]) - 1, Number(match[3]), 12);
    if (Number.isNaN(dt.getTime())) return isoDate;
    return _dateFormatter.format(dt);
  }

  function formatAvgTemp(metrics) {
    if (!metrics || !Number.isFinite(Number(metrics.avg_temp_f))) return "n/a";
    return `${formatNumber(metrics.avg_temp_f, 0)}°F`;
  }

  function formatTempRange(metrics) {
    if (
      !metrics ||
      !Number.isFinite(Number(metrics.min_temp_f)) ||
      !Number.isFinite(Number(metrics.max_temp_f))
    ) {
      return "n/a";
    }
    const lo = formatNumber(metrics.min_temp_f, 0);
    const hi = formatNumber(metrics.max_temp_f, 0);
    return lo === hi ? `${lo}°F` : `${lo}°–${hi}°F`;
  }

  function formatPrecip(value) {
    const num = Number(value);
    if (!Number.isFinite(num)) return "n/a";
    if (num > 0 && num < 0.005) return "<0.01 in";
    return `${num.toFixed(2)} in`;
  }

  function formatClockParts(hour, minute) {
    if (minute === 0 && hour === 12) return { hm: "noon", mer: "" };
    if (minute === 0 && hour === 0) return { hm: "midnight", mer: "" };
    const mer = hour < 12 ? "a.m." : "p.m.";
    const hour12 = hour % 12 === 0 ? 12 : hour % 12;
    return { hm: `${hour12}:${String(minute).padStart(2, "0")}`, mer };
  }

  function parseIsoClock(isoStr) {
    if (typeof isoStr !== "string") return null;
    const match = isoStr.match(/T(\d{2}):(\d{2})/);
    if (!match) return null;
    return { hour: Number(match[1]), minute: Number(match[2]) };
  }

  function formatWindowRange(startIso, endIso) {
    const s = parseIsoClock(startIso);
    const e = parseIsoClock(endIso);
    if (!s || !e) return "n/a";
    const sp = formatClockParts(s.hour, s.minute);
    const ep = formatClockParts(e.hour, e.minute);
    if (sp.mer && sp.mer === ep.mer) {
      return `${sp.hm}–${ep.hm} ${ep.mer}`;
    }
    const startText = `${sp.hm} ${sp.mer}`.trim();
    const endText = `${ep.hm} ${ep.mer}`.trim();
    return `${startText}–${endText}`;
  }

  function formatCutoffLabel(hhmm) {
    if (typeof hhmm !== "string" || !hhmm.includes(":")) return hhmm;
    const [hStr, mStr] = hhmm.split(":");
    const hour = Number(hStr);
    const minute = Number(mStr);
    if (minute === 0 && hour === 12) return "noon";
    if (minute === 0 && hour === 0) return "midnight";
    const mer = hour < 12 ? "a.m." : "p.m.";
    const hour12 = hour % 12 === 0 ? 12 : hour % 12;
    return minute === 0 ? `${hour12} ${mer}` : `${hour12}:${String(minute).padStart(2, "0")} ${mer}`;
  }

  function cutoffRelationForEnd(endIso, finishByHHMM) {
    if (!endIso || !finishByHHMM || !finishByHHMM.includes(":")) return "fits";
    const e = parseIsoClock(endIso);
    if (!e) return "fits";
    const [ch, cm] = finishByHHMM.split(":").map(Number);
    const endMin = e.hour * 60 + e.minute;
    const cutMin = ch * 60 + cm;
    return endMin < cutMin ? "finishes before" : "fits";
  }

  function isSafeHttpsUrl(raw) {
    if (typeof raw !== "string" || !raw.startsWith("https://")) return false;
    try {
      const parsed = new URL(raw);
      return parsed.protocol === "https:" && Boolean(parsed.hostname);
    } catch {
      return false;
    }
  }

  function createBookingLink(url) {
    if (!isSafeHttpsUrl(url)) return null;
    const link = el("a", "booking-link", "Check tee-time availability");
    link.href = url;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    return link;
  }

  function buildWeatherSummary(metrics) {
    const wrap = el("div", "weather-summary");
    const groups = [
      {
        title: "Temp",
        rows: [
          ["Avg temp", formatAvgTemp(metrics)],
          ["Range", formatTempRange(metrics)],
        ],
      },
      {
        title: "Rain",
        rows: [
          ["Peak rain chance", metrics ? `${formatNumber(metrics.max_precip_prob, 0)}%` : "n/a"],
          ["Total rainfall", metrics ? formatPrecip(metrics.total_precip_in) : "n/a"],
        ],
      },
      {
        title: "Wind",
        rows: [
          ["Avg wind", metrics ? `${formatHalfToEven(metrics.avg_wind_mph, 1)} mph` : "n/a"],
          ["Peak gusts", metrics ? `${formatNumber(metrics.max_gust_mph, 1)} mph` : "n/a"],
        ],
      },
      {
        title: "Cloud cover",
        rows: [
          ["Avg cloud cover", metrics ? `${formatNumber(metrics.avg_cloud_cover_pct, 1)}%` : "n/a"],
        ],
      },
    ];
    for (const group of groups) {
      const section = el("section", "summary-group");
      section.appendChild(el("h4", "summary-title", group.title));
      const dl = el("dl", "summary-list");
      for (const [label, value] of group.rows) {
        const line = el("div", "summary-line");
        line.appendChild(el("dt", "", label));
        line.appendChild(el("dd", "", value));
        dl.appendChild(line);
      }
      section.appendChild(dl);
      wrap.appendChild(section);
    }
    return wrap;
  }

  function buildMetricsGrid(metrics) {
    const dl = el("dl", "metrics-grid");
    const items = [
      ["Temp", formatTempRange(metrics)],
      ["Rain prob", metrics ? `${formatNumber(metrics.max_precip_prob, 0)}%` : "n/a"],
      ["Total rain", metrics ? formatPrecip(metrics.total_precip_in) : "n/a"],
      ["Avg wind", metrics ? `${formatHalfToEven(metrics.avg_wind_mph, 1)} mph` : "n/a"],
      ["Peak gusts", metrics ? `${formatNumber(metrics.max_gust_mph, 1)} mph` : "n/a"],
      ["Cloud cover", metrics ? `${formatNumber(metrics.avg_cloud_cover_pct, 1)}%` : "n/a"],
    ];
    for (const [label, value] of items) {
      const wrap = el("div", "metric");
      wrap.appendChild(el("dt", "", label));
      wrap.appendChild(el("dd", "", value));
      dl.appendChild(wrap);
    }
    return dl;
  }

  function formatStartTimeHHMM(isoStr) {
    const parsed = parseIsoClock(isoStr);
    if (!parsed) return "";
    return `${String(parsed.hour).padStart(2, "0")}:${String(parsed.minute).padStart(2, "0")}`;
  }

  function formatSavedRoundSummary(round) {
    const winRange = formatWindowRange(round.start_time, round.end_time);
    const cutoffPart = round.finish_by ? `, finish by ${formatCutoffLabel(round.finish_by)} Pacific Time` : "";
    return `${round.course_name} on ${formatDateLabel(round.date)} (${round.holes} holes, ${winRange}${cutoffPart})`;
  }

  function hideSavedRoundConfirm() {
    state.pendingConfirm = null;
    if (!savedRoundConfirmEl) return;
    savedRoundConfirmEl.hidden = true;
    clearNode(savedRoundConfirmEl);
  }

  function showSavedRoundConfirm(title, lines, confirmLabel, onConfirm, isDestructive) {
    if (!savedRoundConfirmEl) {
      onConfirm();
      return;
    }
    state.pendingConfirm = { onConfirm };
    clearNode(savedRoundConfirmEl);
    savedRoundConfirmEl.appendChild(el("p", "inline-confirm-title", title));
    for (const line of lines) {
      savedRoundConfirmEl.appendChild(el("p", "inline-confirm-detail", line));
    }
    const actions = el("div", "inline-confirm-actions");
    const confirmBtn = el(
      "button",
      isDestructive ? "secondary-btn danger-btn" : "primary-btn",
      confirmLabel
    );
    confirmBtn.type = "button";
    confirmBtn.id = "confirm-saved-action-btn";
    confirmBtn.addEventListener("click", () => {
      const pending = state.pendingConfirm;
      hideSavedRoundConfirm();
      if (pending && typeof pending.onConfirm === "function") {
        pending.onConfirm();
      }
    });
    const cancelBtn = el("button", "secondary-btn", "Cancel");
    cancelBtn.type = "button";
    cancelBtn.addEventListener("click", hideSavedRoundConfirm);
    actions.appendChild(confirmBtn);
    actions.appendChild(cancelBtn);
    savedRoundConfirmEl.appendChild(actions);
    savedRoundConfirmEl.hidden = false;
    if (typeof savedRoundConfirmEl.scrollIntoView === "function") {
      savedRoundConfirmEl.scrollIntoView({ behavior: "auto", block: "nearest" });
    }
    if (typeof confirmBtn.focus === "function") {
      confirmBtn.focus();
    }
  }

  function setSavedRoundFeedback(kind, icon, title, details, metrics, changeLines) {
    const hasDetails = Array.isArray(details) && details.length > 0;
    const hasChanges = Array.isArray(changeLines) && changeLines.length > 0;
    if (!title && !hasDetails && !hasChanges) {
      savedRoundFeedbackEl.hidden = true;
      clearNode(savedRoundFeedbackEl);
      return;
    }
    clearNode(savedRoundFeedbackEl);
    const bannerClass =
      kind === "ok" ? "status-banner qualifying saved-round-feedback-banner" :
      kind === "fail" ? "status-banner fallback saved-round-feedback-banner" :
      kind === "error" ? "inline-error saved-round-feedback-banner" :
      "status-banner neutral saved-round-feedback-banner";
    const wrap = el("div", bannerClass);
    if (kind === "error") {
      wrap.setAttribute("role", "alert");
      wrap.textContent = title;
      savedRoundFeedbackEl.appendChild(wrap);
      savedRoundFeedbackEl.hidden = false;
      return;
    }
    wrap.setAttribute("role", "status");
    wrap.appendChild(createStatusContent(icon, title));
    savedRoundFeedbackEl.appendChild(wrap);
    if (metrics) {
      savedRoundFeedbackEl.appendChild(buildMetricsGrid(metrics));
    }
    if (hasDetails) {
      const ul = el("ul", "reasons-list");
      for (const line of details) {
        ul.appendChild(el("li", "", line));
      }
      savedRoundFeedbackEl.appendChild(ul);
    }
    if (hasChanges) {
      const changesWrap = el("div", "saved-round-changes");
      changesWrap.setAttribute("data-saved-round-changes", "");
      changesWrap.appendChild(el("strong", "", "Changes since saved"));
      const ul = el("ul", "reasons-list");
      for (const line of changeLines) {
        ul.appendChild(el("li", "", line));
      }
      changesWrap.appendChild(ul);
      savedRoundFeedbackEl.appendChild(changesWrap);
    }
    savedRoundFeedbackEl.hidden = false;
  }

  function syncSavedActionButtons() {
    const saveLabel = state.savedRound ? "Replace saved round" : "Save this round";
    for (const btn of document.querySelectorAll("[data-save-round-btn]")) {
      btn.disabled = state.savedBusy;
      btn.textContent = state.savedBusy ? "Working..." : saveLabel;
    }
    const recheckBtn = document.getElementById("recheck-saved-btn");
    if (recheckBtn) {
      recheckBtn.disabled = state.savedBusy;
      recheckBtn.textContent = state.savedBusy ? "Rechecking..." : "Recheck saved round";
    }
    const clearBtn = document.getElementById("clear-saved-btn");
    if (clearBtn) {
      clearBtn.disabled = state.savedBusy;
    }
  }

  function canClearSavedRoundFile() {
    return Boolean(
      state.savedRoundError && state.savedRoundError.startsWith("Your saved round")
    );
  }

  function createClearSavedButton() {
    const clearBtn = el("button", "secondary-btn danger-btn", "Clear saved round");
    clearBtn.type = "button";
    clearBtn.id = "clear-saved-btn";
    clearBtn.addEventListener("click", onClearSavedRound);
    return clearBtn;
  }

  function renderSavedRoundPanel() {
    clearNode(savedRoundContentEl);
    if (state.savedRoundError) {
      const err = el("div", "inline-error", state.savedRoundError);
      err.setAttribute("role", "alert");
      savedRoundContentEl.appendChild(err);
    }
    if (!state.savedRound) {
      savedRoundContentEl.appendChild(
        el("p", "muted", "No saved round yet. Check a course and save a qualifying window to recheck it later.")
      );
      if (canClearSavedRoundFile()) {
        const actions = el("div", "saved-round-actions");
        actions.appendChild(createClearSavedButton());
        savedRoundContentEl.appendChild(actions);
      }
      syncSavedActionButtons();
      return;
    }
    const r = state.savedRound;
    const summary = el("p", "result-meta", formatSavedRoundSummary(r));
    savedRoundContentEl.appendChild(summary);
    const actions = el("div", "saved-round-actions");
    const recheckBtn = el("button", "primary-btn", "Recheck saved round");
    recheckBtn.type = "button";
    recheckBtn.id = "recheck-saved-btn";
    recheckBtn.addEventListener("click", onRecheckSavedRound);
    actions.appendChild(recheckBtn);
    actions.appendChild(createClearSavedButton());
    const bookingLink = createBookingLink(r.booking_url);
    if (bookingLink) {
      bookingLink.classList.add("saved-round-booking-link");
      actions.appendChild(bookingLink);
    }
    savedRoundContentEl.appendChild(actions);
    syncSavedActionButtons();
  }

  async function loadSavedRound() {
    try {
      const resp = await fetch("/api/saved-round");
      const data = await resp.json();
      if (!resp.ok) {
        state.savedRound = null;
        state.savedRoundError = data.error || "Could not load saved round status.";
      } else {
        state.savedRound = data.saved ? data.round : null;
        state.savedRoundError = data.error || null;
      }
    } catch {
      state.savedRound = null;
      state.savedRoundError = "Unable to load saved round status from the local server.";
    }
    renderSavedRoundPanel();
  }

  async function performSaveRound(saveContext, startTimeHHMM) {
    state.savedBusy = true;
    syncSavedActionButtons();
    setSavedRoundFeedback("info", "", "Validating and saving exact window...", []);
    try {
      const resp = await fetch("/api/saved-round", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          course_id: saveContext.course_id,
          date: saveContext.date,
          holes: saveContext.holes,
          start_time: startTimeHHMM,
          finish_by: saveContext.finish_by || null,
        }),
      });
      const data = await resp.json();
      if (!resp.ok) {
        // Preserve previous saved round on disk and in the panel on failed replacement.
        setSavedRoundFeedback(
          "error",
          "",
          data.error || "Could not save that round. Any previously saved round was kept."
        );
        return;
      }
      state.savedRound = data.round;
      state.savedRoundError = null;
      renderSavedRoundPanel();
      setSavedRoundFeedback(
        "ok",
        "✓",
        `Saved: ${formatSavedRoundSummary(data.round)}.`,
        []
      );
    } catch {
      setSavedRoundFeedback(
        "error",
        "",
        "Unable to reach the local server. Any previously saved round was kept."
      );
    } finally {
      state.savedBusy = false;
      syncSavedActionButtons();
    }
  }

  function onSaveRoundClick(saveContext) {
    if (state.savedBusy) return;
    const startTimeHHMM = formatStartTimeHHMM(saveContext.start_time);
    if (!saveContext.course_id || !startTimeHHMM) {
      setSavedRoundFeedback("error", "", "Could not determine the exact window to save.");
      return;
    }

    if (state.savedRound) {
      const currentDesc = formatSavedRoundSummary(state.savedRound);
      const nextRange = formatWindowRange(saveContext.start_time, saveContext.end_time);
      const nextDesc = `${saveContext.course_name} on ${formatDateLabel(saveContext.date)} (${saveContext.holes} holes, ${nextRange})`;
      showSavedRoundConfirm(
        "Replace your saved round?",
        [`Current: ${currentDesc}`, `New: ${nextDesc}`],
        "Replace saved round",
        () => performSaveRound(saveContext, startTimeHHMM)
      );
      return;
    }

    performSaveRound(saveContext, startTimeHHMM);
  }

  async function onRecheckSavedRound() {
    if (state.savedBusy || !state.savedRound) return;
    hideSavedRoundConfirm();
    state.savedBusy = true;
    syncSavedActionButtons();
    setSavedRoundFeedback("info", "", "Rechecking saved round against fresh forecast...", []);
    try {
      const resp = await fetch("/api/saved-round/recheck", { method: "POST" });
      const data = await resp.json();
      if (!resp.ok) {
        const msg =
          resp.status === 502
            ? data.error || "Unable to fetch forecast data right now. Recheck is inconclusive."
            : data.error || "Could not recheck the saved round.";
        setSavedRoundFeedback(resp.status === 502 ? "info" : "error", "", msg, []);
        return;
      }
      const winRange =
        data.start_time && data.end_time ? formatWindowRange(data.start_time, data.end_time) : "n/a";
      const header = `${data.course} on ${formatDateLabel(data.date)} (${data.holes} holes, ${winRange})`;
      const changeDetails = [];
      if (data.status === "still_qualifies" || data.status === "no_longer_qualifies") {
        if (data.has_baseline === false) {
          changeDetails.push(
            "No saved baseline from when this round was saved; showing current forecast only."
          );
        } else if (Array.isArray(data.changes) && data.changes.length > 0) {
          for (const line of data.changes) {
            changeDetails.push(line);
          }
        } else if (data.has_baseline === true) {
          changeDetails.push("No displayed metric changes since saved.");
        }
      }
      if (data.status === "still_qualifies") {
        setSavedRoundFeedback(
          "ok",
          "✓",
          `Still qualifies: ${header}.`,
          data.reasons || [],
          data.metrics || null,
          changeDetails
        );
      } else if (data.status === "no_longer_qualifies") {
        const details = [
          ...(data.reasons || []),
          "No alternative window was ranked or substituted.",
        ];
        setSavedRoundFeedback(
          "fail",
          "⚠",
          `No longer qualifies: ${header}.`,
          details,
          data.metrics || null,
          changeDetails
        );
      } else if (data.status === "forecast_incomplete") {
        const details = [
          ...(data.reasons || []),
          "Missing or null data is inconclusive and is never treated as qualifying or failing.",
        ];
        setSavedRoundFeedback(
          "info",
          "",
          `Inconclusive — forecast incomplete: ${header}.`,
          details,
          null,
          null
        );
      } else {
        setSavedRoundFeedback(
          "info",
          "",
          data.error || "Inconclusive — could not verify the saved round.",
          [],
          null,
          null
        );
      }
    } catch {
      setSavedRoundFeedback(
        "info",
        "",
        "Inconclusive — unable to reach the local server to recheck the saved round.",
        []
      );
    } finally {
      state.savedBusy = false;
      syncSavedActionButtons();
    }
  }

  async function performClearSavedRound() {
    state.savedBusy = true;
    syncSavedActionButtons();
    setSavedRoundFeedback("info", "", "Clearing saved round...", []);
    try {
      const resp = await fetch("/api/saved-round", { method: "DELETE" });
      const data = await resp.json();
      if (!resp.ok) {
        setSavedRoundFeedback(
          "error",
          "",
          data.error || "Could not clear the saved round. Your saved round was kept."
        );
        return;
      }
      state.savedRound = null;
      state.savedRoundError = null;
      renderSavedRoundPanel();
      setSavedRoundFeedback("ok", "✓", "Saved round cleared.", []);
    } catch {
      setSavedRoundFeedback(
        "error",
        "",
        "Unable to reach the local server. Your saved round was kept."
      );
    } finally {
      state.savedBusy = false;
      syncSavedActionButtons();
    }
  }

  function onClearSavedRound() {
    if (state.savedBusy || (!state.savedRound && !canClearSavedRoundFile())) return;
    const title = state.savedRound
      ? "Clear your saved round?"
      : "Clear your unreadable saved round?";
    const lines = state.savedRound ? [formatSavedRoundSummary(state.savedRound)] : [];
    showSavedRoundConfirm(title, lines, "Confirm clear", performClearSavedRound, true);
  }

  function buildWindowCard(courseName, windowData, qualified, reasons, saveContext, options) {
    const isCompact = Boolean(options && options.compact);
    const cardClasses = [
      "scorecard-row",
      qualified ? "qualifying-row" : "fallback-row",
      isCompact ? "compact-row" : "",
    ]
      .filter(Boolean)
      .join(" ");
    const card = el("article", cardClasses);
    const head = el("div", "row-head");

    const titleWrap = el("div", "row-title-wrap");
    titleWrap.appendChild(el("h3", "course-title", courseName));
    const badge = el(
      "span",
      `row-label ${qualified ? "" : "fallback-label"}`
    );
    badge.appendChild(
      createStatusContent(
        qualified ? "✓" : "⚠",
        qualified
          ? "Meets preferences"
          : "Unqualified fallback — does not meet preferences"
      )
    );
    titleWrap.appendChild(badge);

    const windowBlock = el("div", "window-block");
    windowBlock.appendChild(el("span", "window-label", "Playing window"));
    windowBlock.appendChild(
      el("div", "window-time", formatWindowRange(windowData.start_time, windowData.end_time))
    );
    head.appendChild(titleWrap);
    head.appendChild(windowBlock);
    card.appendChild(head);

    card.appendChild(buildWeatherSummary(windowData.metrics));

    const reasonList = Array.isArray(reasons) && reasons.length > 0 ? reasons : windowData.reasons || [];
    if (reasonList.length > 0) {
      if (isCompact && reasonList.length > 1) {
        const ul = el("ul", "reasons-list");
        ul.appendChild(el("li", "", reasonList[0]));
        card.appendChild(ul);

        const details = el("details", "more-reasons");
        const extraCount = reasonList.length - 1;
        details.appendChild(
          el("summary", "", `More reasons (${extraCount})`)
        );
        const extraUl = el("ul", "reasons-list more-reasons-list");
        for (const reason of reasonList.slice(1)) {
          extraUl.appendChild(el("li", "", reason));
        }
        details.appendChild(extraUl);
        card.appendChild(details);
      } else {
        const ul = el("ul", "reasons-list");
        for (const reason of reasonList) {
          ul.appendChild(el("li", "", reason));
        }
        card.appendChild(ul);
      }
    }

    if (qualified && saveContext && saveContext.course_id && windowData.start_time) {
      const saveBtn = el(
        "button",
        "secondary-btn save-round-btn",
        state.savedRound ? "Replace saved round" : "Save this round"
      );
      saveBtn.type = "button";
      saveBtn.setAttribute("data-save-round-btn", "");
      saveBtn.disabled = state.savedBusy;
      saveBtn.addEventListener("click", () => {
        onSaveRoundClick({
          course_id: saveContext.course_id,
          course_name: courseName,
          date: saveContext.date,
          holes: saveContext.holes,
          finish_by: saveContext.finish_by || null,
          start_time: windowData.start_time,
          end_time: windowData.end_time,
        });
      });
      card.appendChild(saveBtn);
    }
    return card;
  }

  function renderBookingLinks(links) {
    const safeLinks = (Array.isArray(links) ? links : []).filter((item) => isSafeHttpsUrl(item.url));
    if (safeLinks.length === 0) return null;

    const section = el("section", "booking-section");
    section.appendChild(el("h3", "", "Course tee-time pages"));
    section.appendChild(
      el(
        "p",
        "result-meta",
        "Forecast windows reflect weather only and do not guarantee tee-time availability."
      )
    );
    const ul = el("ul", "booking-list");

    for (const item of safeLinks) {
      const li = el("li", "booking-item");
      const nameWrap = el("div");
      nameWrap.appendChild(el("strong", "", item.course));
      if (item.is_fallback) {
        nameWrap.appendChild(
          el(
            "span",
            "booking-note",
            "Unqualified fallback — check availability only, not a recommendation to book."
          )
        );
      }

      const link = createBookingLink(item.url);
      if (!link) continue;

      li.appendChild(nameWrap);
      li.appendChild(link);
      ul.appendChild(li);
    }

    section.appendChild(ul);
    return section;
  }

  function renderIssuesSection(result) {
    const lines = [];
    for (const item of result.schedule_conflicts || []) {
      lines.push(`Schedule conflict — ${item.course}: ${item.reason}`);
    }
    for (const item of result.insufficient_data || []) {
      lines.push(`Insufficient data — ${item.course}: ${item.reason}`);
    }
    for (const item of result.forecast_failures || []) {
      lines.push(`Forecast failure — ${item.course}: ${item.error}`);
    }
    for (const item of result.unresolved || []) {
      lines.push(`Unresolved course — ${item.query}: ${item.reason}`);
    }
    if (lines.length === 0) return null;

    const section = el("section", "issues-section");
    section.appendChild(el("h3", "", "Separate notes"));
    const ul = el("ul");
    for (const text of lines) {
      ul.appendChild(el("li", "", text));
    }
    section.appendChild(ul);
    return section;
  }

  function appendFallbackReasonNote(parent, reasons, windowData) {
    const reasonList =
      Array.isArray(reasons) && reasons.length > 0
        ? reasons
        : (windowData && Array.isArray(windowData.reasons) ? windowData.reasons : []);
    const first = reasonList.length > 0 && typeof reasonList[0] === "string"
      ? reasonList[0].trim()
      : "";
    if (!first) return;
    const suffix = first.endsWith(".") ? "" : ".";
    parent.appendChild(
      el(
        "p",
        "cutoff-note",
        `One reason this window missed your preferences: ${first}${suffix}`
      )
    );
  }

  function renderResults(data) {
    clearNode(resultsContentEl);

    if (data.mode === "ask_reply") {
      return;
    }

    state.hasScorecard = true;
    setStaleNote(false);
    syncSearchChangedNote();
    showAskError("");
    if (!state.askBusy) {
      showAskStatus("", "");
    }

    const header = el("div", "result-header");
    const cutoffText = data.finish_by ? ` · Finish by ${formatCutoffLabel(data.finish_by)}` : "";
    header.appendChild(
      el(
        "p",
        "result-meta",
        `${formatDateLabel(data.date)} · ${data.holes} holes (est. ${data.estimated_duration_hours} hrs)${cutoffText} · Pacific Time`
      )
    );
    resultsContentEl.appendChild(header);

    const status = data.status;
    if (data.mode === "single") {
      if (data.error && !data.status) {
        resultsContentEl.appendChild(makeStatusBanner("status-banner neutral", "", data.error, true));
        return;
      }

      if (status === "ok" && Array.isArray(data.windows) && data.windows.length > 0) {
        resultsContentEl.appendChild(
          makeStatusBanner("status-banner qualifying", "✓", `Qualifying window found for ${data.course}`, true)
        );
        if (data.finish_by) {
          resultsContentEl.appendChild(
            el("p", "cutoff-note", `This window fits your ${formatCutoffLabel(data.finish_by)} cutoff.`)
          );
        }
        resultsContentEl.appendChild(
          buildWindowCard(data.course, data.windows[0], true, data.windows[0].reasons, {
            course_id: data.course_id,
            date: data.date,
            holes: data.holes,
            finish_by: data.finish_by,
          })
        );

        if (data.windows.length > 1) {
          const alt = el("section", "alt-windows");
          alt.appendChild(el("h3", "", "Other qualifying playing windows"));
          const tableWrap = el("div", "alt-table-wrap");
          const table = el("table", "alt-table");
          const thead = el("thead");
          const hrow = el("tr");
          const cols = [
            { label: "Playing window", numeric: false },
            { label: "Temp", numeric: true },
            { label: "Rain prob", numeric: true },
            { label: "Total rain", numeric: true },
            { label: "Avg wind", numeric: true },
            { label: "Gusts", numeric: true },
            { label: "Cloud", numeric: true },
          ];
          for (const col of cols) {
            const th = el("th", col.numeric ? "num-col" : "", col.label);
            th.setAttribute("scope", "col");
            hrow.appendChild(th);
          }
          thead.appendChild(hrow);
          table.appendChild(thead);
          const tbody = el("tbody");
          for (const win of data.windows.slice(1)) {
            const tr = el("tr");
            tr.appendChild(el("td", "", formatWindowRange(win.start_time, win.end_time)));
            tr.appendChild(el("td", "num-col", formatTempRange(win.metrics)));
            tr.appendChild(el("td", "num-col", `${formatFixed(win.metrics.max_precip_prob, 0)}%`));
            tr.appendChild(el("td", "num-col", formatPrecip(win.metrics.total_precip_in)));
            tr.appendChild(el("td", "num-col", `${formatHalfToEvenFixed(win.metrics.avg_wind_mph, 1)} mph`));
            tr.appendChild(el("td", "num-col", `${formatFixed(win.metrics.max_gust_mph, 1)} mph`));
            tr.appendChild(el("td", "num-col", `${formatFixed(win.metrics.avg_cloud_cover_pct, 1)}%`));
            tbody.appendChild(tr);
          }
          table.appendChild(tbody);
          tableWrap.appendChild(table);
          alt.appendChild(tableWrap);
          resultsContentEl.appendChild(alt);
        }
      } else if (status === "fallback" && data.fallback && data.fallback.window) {
        const win = data.fallback.window;
        resultsContentEl.appendChild(
          makeStatusBanner(
            "status-banner fallback",
            "⚠",
            `No ${data.holes}-hole window qualified for ${data.course}`,
            true
          )
        );
        if (data.finish_by) {
          const relation = cutoffRelationForEnd(win.end_time, data.finish_by);
          resultsContentEl.appendChild(
            el(
              "p",
              "cutoff-note",
              `The unqualified fallback ${relation} your ${formatCutoffLabel(data.finish_by)} cutoff, but it does not meet your weather preferences.`
            )
          );
        } else {
          resultsContentEl.appendChild(
            el(
              "p",
              "cutoff-note",
              "This is an unqualified fallback window that does not meet your weather preferences."
            )
          );
        }
        appendFallbackReasonNote(resultsContentEl, win.reasons, win);
        resultsContentEl.appendChild(buildWindowCard(data.course, win, false, win.reasons));
      } else if (status === "schedule_conflict") {
        const explanation =
          (data.fallback && data.fallback.explanation) ||
          "Schedule conflict: no hourly tee-off window fits the requested duration and finish-by cutoff.";
        resultsContentEl.appendChild(makeStatusBanner("status-banner neutral", "", explanation, true));
      } else {
        const explanation =
          (data.fallback && data.fallback.explanation) ||
          "Insufficient forecast data to evaluate a complete round window.";
        resultsContentEl.appendChild(makeStatusBanner("status-banner neutral", "", explanation, true));
      }
    } else {
      const checkedCount = Array.isArray(data.ranked_courses) ? data.ranked_courses.length : 0;
      const courseWord = checkedCount === 1 ? "course" : "courses";
      if (status === "ok") {
        resultsContentEl.appendChild(
          makeStatusBanner(
            "status-banner qualifying",
            "✓",
            `Best weather among ${checkedCount} ${courseWord}: ${data.winner}`,
            true
          )
        );
        if (data.finish_by) {
          resultsContentEl.appendChild(
            el("p", "cutoff-note", `All shown windows fit your ${formatCutoffLabel(data.finish_by)} cutoff.`)
          );
        }
      } else if (status === "tie") {
        const tiedNames = (data.tied_courses || []).join(", ");
        resultsContentEl.appendChild(
          makeStatusBanner("status-banner qualifying", "✓", `Exact tie: ${tiedNames}`, true)
        );
        if (data.finish_by) {
          resultsContentEl.appendChild(
            el("p", "cutoff-note", `All shown windows fit your ${formatCutoffLabel(data.finish_by)} cutoff.`)
          );
        }
      } else if (status === "fallback") {
        resultsContentEl.appendChild(
          makeStatusBanner(
            "status-banner fallback",
            "⚠",
            `No ${data.holes}-hole window qualified at any of the ${checkedCount} checked ${courseWord}`,
            true
          )
        );
        if (data.finish_by) {
          resultsContentEl.appendChild(
            el(
              "p",
              "cutoff-note",
              `These unqualified fallback windows fit your ${formatCutoffLabel(data.finish_by)} cutoff, but miss your weather preferences.`
            )
          );
        } else {
          resultsContentEl.appendChild(
            el(
              "p",
              "cutoff-note",
              "These are unqualified fallback windows that miss your weather preferences."
            )
          );
        }
        const topFallback = (data.ranked_courses || []).find(
          (entry) => entry && entry.best_window
        );
        if (topFallback) {
          appendFallbackReasonNote(
            resultsContentEl,
            topFallback.reasons,
            topFallback.best_window
          );
        }
      } else if (status === "schedule_conflict") {
        resultsContentEl.appendChild(
          makeStatusBanner(
            "status-banner neutral",
            "",
            data.summary || "Schedule conflict: no tee-off window fits your requested duration and cutoff.",
            true
          )
        );
      } else {
        resultsContentEl.appendChild(
          makeStatusBanner(
            "status-banner neutral",
            "",
            data.summary || "No checked course had usable forecast data.",
            true
          )
        );
      }

      for (const entry of data.ranked_courses || []) {
        if (!entry.best_window) continue;
        resultsContentEl.appendChild(
          buildWindowCard(
            entry.course,
            entry.best_window,
            Boolean(entry.qualified),
            entry.reasons,
            entry.qualified
              ? {
                  course_id: entry.course_id,
                  date: data.date,
                  holes: data.holes,
                  finish_by: data.finish_by,
                }
              : null,
            { compact: true }
          )
        );
      }

      const issuesEl = renderIssuesSection(data);
      if (issuesEl) resultsContentEl.appendChild(issuesEl);
    }

    const bookingEl = renderBookingLinks(data.booking_links);
    if (bookingEl) resultsContentEl.appendChild(bookingEl);
  }

  function setLoading(loading) {
    state.busy = loading;
    const resultsPanel = document.getElementById("results-panel");
    if (resultsLoadingEl) resultsLoadingEl.hidden = !loading;
    if (loading) {
      submitBtn.disabled = true;
      submitBtn.textContent = "Checking forecast...";
      if (resultsPanel) resultsPanel.setAttribute("aria-busy", "true");
      if (!state.hasScorecard) {
        setStaleNote(false);
      }
    } else {
      if (resultsPanel) resultsPanel.removeAttribute("aria-busy");
      syncSubmitButtonState();
    }
  }

  function setAskLoading(loading) {
    state.askBusy = loading;
    askBtn.disabled = loading;
    if (loading) {
      askBtn.textContent = "Asking assistant...";
      showAskStatus("Checking with local assistant...", "This can be slow and may time out (up to 90s default).");
      setStaleNote(true);
    } else {
      askBtn.textContent = "Ask the assistant";
    }
  }

  function focusResultsHeading() {
    const resultsPanel = document.getElementById("results-panel");
    const resultsHeading = document.getElementById("results-heading");
    const isMobile =
      typeof window !== "undefined" &&
      typeof window.matchMedia === "function" &&
      window.matchMedia("(max-width: 780px)").matches;
    if (isMobile && resultsPanel && typeof resultsPanel.scrollIntoView === "function") {
      const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      resultsPanel.scrollIntoView({ behavior: reducedMotion ? "auto" : "smooth", block: "start" });
    }
    if (resultsHeading && typeof resultsHeading.focus === "function") {
      resultsHeading.focus({ preventScroll: true });
    }
  }

  function renderCatalogError(message) {
    clearNode(courseListEl);
    const wrap = el("div", "catalog-error");
    const err = el("div", "inline-error", message);
    err.setAttribute("role", "alert");
    const retryBtn = el("button", "secondary-btn", "Retry");
    retryBtn.type = "button";
    retryBtn.id = "retry-catalog-btn";
    retryBtn.addEventListener("click", loadCatalog);
    wrap.appendChild(err);
    wrap.appendChild(retryBtn);
    courseListEl.appendChild(wrap);
  }

  function formatTimezoneLabel(tz) {
    if (tz === "America/Los_Angeles") return "Pacific Time";
    return tz || "Pacific Time";
  }

  async function loadCatalog() {
    clearNode(courseListEl);
    courseListEl.appendChild(el("p", "muted", "Loading course catalog..."));
    try {
      const resp = await fetch("/api/courses");
      const data = await resp.json();
      if (!resp.ok) {
        renderCatalogError(data.error || "Could not load the course catalog.");
        return;
      }
      state.courses = Array.isArray(data.courses) ? data.courses : [];
      state.coursesById = new Map(state.courses.map((c) => [c.id, c]));
      state.maxCourses = (data.defaults && data.defaults.max_comparison_courses) || 3;
      state.favorites = data.favorites || { configured: false, course_ids: [], error: null };
      state.selectedSortIds = new Set(state.selectedIds);

      if (data.defaults) {
        const d = data.defaults;
        defaultsNoteEl.textContent =
          `Default thresholds: ${formatPrecip(d.max_precip_total_in)} rain, ` +
          `≤${formatNumber(d.max_precip_prob, 0)}% rain probability, ` +
          `≤${formatNumber(d.max_wind_mph, 0)} mph average wind, ` +
          `≤${formatNumber(d.max_gust_mph, 0)} mph peak gusts ` +
          `(${String(d.start_hour).padStart(2, "0")}:00–${String(d.end_hour).padStart(2, "0")}:00 ${formatTimezoneLabel(d.timezone)}).`;
      }

      updateSelectionCount();
      renderCourseList();
      renderFavoritesState();
    } catch {
      renderCatalogError("Unable to load the course catalog from the local server.");
    }
  }

  async function onSubmit(event) {
    event.preventDefault();
    if (state.busy) return;
    showFormError("");
    clearInvalidFields();

    const mode = getSelectionMode();
    const date = roundDateEl.value.trim();
    const holes = getHoles();
    const finishBy = finishByEl.value.trim() || null;

    if (!date) {
      showFormError("Please choose a date.");
      markFieldInvalid(roundDateEl);
      return;
    }

    if (mode === "courses" && state.selectedIds.size === 0) {
      showFormError("Select 1 to 3 courses, or choose My favorites.");
      markFieldInvalid(courseFilterEl);
      return;
    }

    if (mode === "favorites" && state.favoritesEditorOpen) {
      return;
    }

    if (mode === "favorites" && !state.favorites.configured) {
      showFormError(
        state.favorites.error ||
          "No favorites configured yet. Switch to Select courses to pick manually."
      );
      return;
    }

    const submittedKey = currentSearchKey();
    setLoading(true);
    try {
      const resp = await fetch("/api/forecast", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          mode,
          courses: mode === "courses" ? Array.from(state.selectedIds) : [],
          date,
          holes,
          finish_by: finishBy,
        }),
      });
      const data = await resp.json();
      if (!resp.ok) {
        const errMsg = data.error || "Could not check the forecast.";
        showFormError(errMsg);
        const invalidEl = detectInvalidFieldFromError(errMsg);
        if (invalidEl && mode === "courses") {
          markFieldInvalid(invalidEl);
        } else if (invalidEl === finishByEl || invalidEl === roundDateEl) {
          markFieldInvalid(invalidEl);
        }
        if (state.hasScorecard) {
          setStaleNote(
            true,
            "Showing the last successful forecast check (your latest request did not succeed)."
          );
          syncSearchChangedNote();
        }
        return;
      }
      state.lastSearchKey = submittedKey;
      renderResults(data);
      focusResultsHeading();
    } catch {
      showFormError("Unable to reach the local server.");
      if (state.hasScorecard) {
        setStaleNote(
          true,
          "Showing the last successful forecast check (your latest request did not succeed)."
        );
        syncSearchChangedNote();
      }
    } finally {
      setLoading(false);
    }
  }

  async function onAskSubmit(event) {
    event.preventDefault();
    if (state.askBusy) return;
    showAskError("");

    const prompt = askPromptEl.value.trim();
    if (!prompt) {
      showAskStatus("", "");
      showAskError("Enter a question for the assistant, or use the forecast form above.");
      setStaleNote(true);
      return;
    }

    setAskLoading(true);
    try {
      const resp = await fetch("/api/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt }),
      });
      const data = await resp.json();
      if (!resp.ok) {
        showAskStatus("", "");
        showAskError(data.error || "The assistant could not complete that request.");
        setStaleNote(true);
        return;
      }
      if (data.mode === "ask_reply") {
        showAskStatus("Assistant reply (no checked forecast)", data.message || "");
        setStaleNote(true);
        return;
      }
      showAskStatus("", "");
      state.lastSearchKey = "";
      renderResults(data);
      focusResultsHeading();
    } catch {
      showAskStatus("", "");
      showAskError("Unable to reach the local server.");
      setStaleNote(true);
    } finally {
      setAskLoading(false);
    }
  }

  for (const radio of form.querySelectorAll('input[name="selection_mode"]')) {
    radio.addEventListener("change", () => {
      showFormError("");
      courseFilterEl.removeAttribute("aria-invalid");
      if (getSelectionMode() === "courses") {
        state.selectedSortIds = new Set(state.selectedIds);
        renderCourseList();
      }
      renderFavoritesState();
      syncSearchChangedNote();
    });
  }

  for (const radio of form.querySelectorAll('input[name="holes"]')) {
    radio.addEventListener("change", syncSearchChangedNote);
  }
  roundDateEl.addEventListener("input", () => {
    roundDateEl.removeAttribute("aria-invalid");
    syncSearchChangedNote();
  });
  roundDateEl.addEventListener("change", () => {
    roundDateEl.removeAttribute("aria-invalid");
    syncSearchChangedNote();
  });
  finishByEl.addEventListener("input", () => {
    finishByEl.removeAttribute("aria-invalid");
    syncSearchChangedNote();
  });

  courseFilterEl.addEventListener("input", () => {
    courseFilterEl.removeAttribute("aria-invalid");
    state.selectedSortIds = new Set(state.selectedIds);
    renderCourseList();
  });
  favoritesFilterEl.addEventListener("input", renderFavoritesCourseList);
  askPromptEl.addEventListener("input", updateAskCharCount);
  if (typeof document.addEventListener === "function") {
    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape" && state.pendingConfirm) {
        hideSavedRoundConfirm();
      }
    });
  }
  manageFavoritesBtn.addEventListener("click", openFavoritesEditor);
  favoritesSaveBtn.addEventListener("click", onSaveFavorites);
  favoritesCancelBtn.addEventListener("click", closeFavoritesEditor);
  form.addEventListener("submit", onSubmit);
  askForm.addEventListener("submit", onAskSubmit);

  setDefaultDate();
  updateAskCharCount();
  loadCatalog();
  loadSavedRound();
})();
