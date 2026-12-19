(() => {
  "use strict";

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

  const state = {
    snapshot: null,
    qrInterval: null,
    sse: null,
    selectedHistoryDev: null,
  };

  function escapeHtml(val) {
    return String(val ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function showToast(msg, kind = "ok") {
    const region = $("#toast-region");
    if (!region) return;
    const el = document.createElement("div");
    el.className = `toast ${kind}`;
    el.textContent = msg;
    region.appendChild(el);
    setTimeout(() => {
      el.remove();
    }, 4200);
  }

  function setAlert(msg) {
    const el = $("#global-alert");
    if (!el) return;
    if (!msg) {
      el.hidden = true;
      el.textContent = "";
    } else {
      el.hidden = false;
      el.textContent = msg;
    }
  }

  async function api(path, { method = "GET", body = undefined } = {}) {
    const opts = { method, headers: {} };
    if (body !== undefined) {
      opts.headers["Content-Type"] = "application/json";
      opts.body = JSON.stringify(body);
    }
    const resp = await fetch(path, opts);
    const ct = resp.headers.get("content-type") || "";
    const data = ct.includes("application/json") ? await resp.json() : await resp.text();
    if (!resp.ok) {
      const errMsg =
        typeof data === "object" && data && data.error
          ? data.error
          : `HTTP ${resp.status}`;
      throw new Error(errMsg);
    }
    return data;
  }

  async function withButtonBusy(btn, busyText, fn) {
    if (!btn) return fn();
    const orig = btn.innerHTML;
    btn.disabled = true;
    if (busyText) btn.textContent = busyText;
    try {
      return await fn();
    } finally {
      btn.disabled = false;
      btn.innerHTML = orig;
    }
  }

  function fmtDuration(sec) {
    const s = Math.max(0, Math.round(Number(sec) || 0));
    const m = Math.floor(s / 60);
    const r = s % 60;
    return `${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`;
  }

  function fmtBytes(bytes) {
    const b = Number(bytes) || 0;
    if (b < 1024) return `${b} B`;
    if (b < 1024 * 1024) return `${(b / 1024).toFixed(1)} KB`;
    return `${(b / (1024 * 1024)).toFixed(2)} MB`;
  }

  function fmtUnixTime(ts) {
    const n = Number(ts);
    if (!Number.isFinite(n) || n <= 0) return "--:--:--";
    const ms = n < 1e12 ? n * 1000 : n;
    return new Date(ms).toLocaleTimeString([], {
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
      hour12: false,
    });
  }

  function fmtUnixRange(st, ed) {
    const s = Number(st);
    const e = Number(ed);
    const dur =
      Number.isFinite(s) && Number.isFinite(e) && e >= s
        ? Math.round((e - s) / (s < 1e12 ? 1 : 1000))
        : 0;
    return `${fmtUnixTime(s)} - ${fmtUnixTime(e)} (${fmtDuration(dur)})`;
  }

  // ------------------------------------------------------------------
  // Rendering: Auth, Stepper, KPIs, Environment
  // ------------------------------------------------------------------
  function renderTopAndAuth(snap) {
    const auth = snap.auth_status || {};
    const disc = snap.discovery || {};
    const mqtt = snap.mqtt || {};
    const rec = snap.recorder || {};
    const streams = snap.streams || {};
    const activeStreamIds = Object.keys(streams);
    const activeRecIds = Object.keys(rec.active || {});

    const badgeAuth = $("#badge-auth");
    const authState = auth.state || "idle";
    if (auth.authenticated) {
      badgeAuth.className = "badge badge-ok";
      badgeAuth.textContent = `Auth: ${auth.region || "EU"}`;
    } else if (authState === "qr_pending") {
      badgeAuth.className = "badge badge-warn";
      badgeAuth.textContent = "Auth: QR pending";
    } else if (authState === "error") {
      badgeAuth.className = "badge badge-error";
      badgeAuth.textContent = "Auth: error";
    } else {
      badgeAuth.className = "badge badge-muted";
      badgeAuth.textContent = "Auth: idle";
    }

    const badgeMqtt = $("#badge-mqtt");
    badgeMqtt.className = mqtt.connected ? "badge badge-ok" : "badge badge-muted";
    badgeMqtt.textContent = mqtt.connected ? "MQTT: connected" : "MQTT: offline";

    $("#auth-status-text").textContent = auth.status_text || "";
    $("#btn-logout").hidden = !auth.authenticated;
    $("#kv-region").textContent = auth.region || "--";
    $("#kv-cloud").textContent = auth.mqtt_url_cpplus || (auth.dev_id_prefix ? "cpplus" : "--");
    $("#kv-fp").textContent = auth.sid_fingerprint && auth.sid_fingerprint !== "<none>" ? auth.sid_fingerprint : "--";
    const ageDays = auth.session_age_days;
    const ttlExpected = Number(auth.session_lifetime_days_expected || 3.0);
    const remDays = ageDays !== null && ageDays !== undefined ? Math.max(0, ttlExpected - ageDays).toFixed(2) : null;
    $("#kv-age").textContent =
      ageDays !== null && ageDays !== undefined
        ? `${ageDays} d (~${remDays} d left)`
        : "--";

    const expBanner = $("#expiry-banner");
    if (auth.nearing_expiry && auth.authenticated) {
      expBanner.hidden = false;
      expBanner.textContent = `Session is ${ageDays} days old (cloud cookies expire after ~${ttlExpected} days). Scan a fresh QR before expiry.`;
    } else {
      expBanner.hidden = true;
    }

    const qrImg = $("#qr-img");
    const qrPh = $("#qr-placeholder");
    const timerWrap = $("#qr-timer-wrap");
    const chall = auth.challenge;
    if (authState === "qr_pending" && chall && chall.has_image && !auth.authenticated) {
      qrPh.hidden = true;
      qrImg.hidden = false;
      if (!qrImg.dataset.loaded || qrImg.dataset.token !== String(chall.qr_fp || "")) {
        qrImg.src = `/api/auth/qr.png?ts=${Date.now()}`;
        qrImg.dataset.loaded = "1";
        qrImg.dataset.token = String(chall.qr_fp || "");
      }
      timerWrap.hidden = false;
      startQrCountdown(Number(chall.ttl_seconds || 0), 300);
    } else {
      stopQrCountdown();
      timerWrap.hidden = true;
      qrImg.hidden = true;
      qrPh.hidden = false;
      delete qrImg.dataset.loaded;
    }

    // KPIs
    $("#kpi-cameras").textContent = `${disc.online_count || 0} / ${disc.camera_count || 0}`;
    $("#kpi-disc-ms").textContent =
      disc.discovery_ms !== null && disc.discovery_ms !== undefined
        ? `Discovery: ${disc.discovery_ms} ms`
        : "Discovery: --";
    $("#kpi-streams").textContent = String(activeStreamIds.length);
    $("#kpi-mqtt-ms").textContent =
      mqtt.mqtt_connect_ms !== null && mqtt.mqtt_connect_ms !== undefined
        ? `MQTT: ${mqtt.mqtt_connect_ms} ms`
        : "MQTT: --";
    $("#kpi-recorders").textContent = String(activeRecIds.length);
    const pol = rec.policy || {};
    $("#kpi-policy-sub").textContent = `${Math.round((pol.chunk_seconds || 900) / 60)}m @ ${pol.target_fps || 5} fps`;
    const vault = rec.vault || {};
    $("#kpi-vault").textContent = `${vault.total_mb ?? 0} MB`;
    $("#kpi-vault-count").textContent = `${vault.chunk_count ?? 0} sealed chunk(s)`;

    // Stepper
    const hasCams = (disc.cameras || []).length > 0;
    const hasStream = activeStreamIds.length > 0;
    const hasRecOrChunks = activeRecIds.length > 0 || (vault.chunk_count || 0) > 0;
    const hasHistory = Object.keys(snap.history || {}).length > 0;
    setStep("#step-1", auth.authenticated ? "done" : authState === "qr_pending" ? "active" : "");
    setStep("#step-2", hasCams ? "done" : auth.authenticated ? "active" : "");
    setStep("#step-3", hasStream ? "done" : hasCams ? "active" : "");
    setStep("#step-4", hasRecOrChunks ? "done" : hasStream ? "active" : "");
    setStep("#step-5", hasHistory ? "done" : hasCams ? "active" : "");

    $("#btn-discover").disabled = !auth.authenticated;
    $("#btn-probe-all").disabled = !auth.authenticated || !hasCams;
    $("#btn-stream-multi").disabled = !auth.authenticated || !(disc.online_count > 0);
    $("#btn-stop-all").disabled = activeStreamIds.length === 0;
  }

  function setStep(sel, cls) {
    const el = $(sel);
    if (!el) return;
    el.className = "step-chip" + (cls ? ` ${cls}` : "");
  }

  function startQrCountdown(rem, total) {
    stopQrCountdown();
    let left = Math.max(0, Math.round(rem));
    const maxT = Math.max(1, total);
    const update = () => {
      $("#qr-seconds").textContent = `${left}s`;
      $("#qr-progress").style.width = `${Math.min(100, (left / maxT) * 100)}%`;
    };
    update();
    state.qrInterval = setInterval(() => {
      left = Math.max(0, left - 1);
      update();
      if (left <= 0) stopQrCountdown();
    }, 1000);
  }

  function stopQrCountdown() {
    if (state.qrInterval) {
      clearInterval(state.qrInterval);
      state.qrInterval = null;
    }
  }

  // ------------------------------------------------------------------
  // Cameras Inventory
  // ------------------------------------------------------------------
  function renderCameras(snap) {
    const container = $("#cameras-container");
    const cameras = (snap.discovery && snap.discovery.cameras) || [];
    const activeStreams = snap.streams || {};

    // Sync history & POS camera dropdowns safely
    const histSel = $("#history-camera");
    const posSel = $("#pos-camera");
    const prevSel = histSel.value || state.selectedHistoryDev;
    const prevPos = posSel ? posSel.value : "";
    if (cameras.length) {
      const opts = cameras
        .map(
          (c) =>
            `<option value="${escapeHtml(c.device_id)}">${escapeHtml(c.name)} (${escapeHtml(
              c.device_id
            )})</option>`
        )
        .join("");
      histSel.innerHTML = opts;
      if (posSel) posSel.innerHTML = opts;
      if (prevSel && cameras.some((c) => c.device_id === prevSel)) {
        histSel.value = prevSel;
      }
      if (posSel && prevPos && cameras.some((c) => c.device_id === prevPos)) {
        posSel.value = prevPos;
      }
      state.selectedHistoryDev = histSel.value;
    } else {
      histSel.innerHTML = `<option value="">Authenticate to select a camera</option>`;
      if (posSel) posSel.innerHTML = `<option value="">No cameras</option>`;
    }

    if (!cameras.length) {
      container.innerHTML = `<div class="empty-state">${
        snap.auth_status && snap.auth_status.authenticated
          ? "No cameras discovered on this account yet."
          : "Authenticate or restore a saved session to inspect cameras."
      }</div>`;
      return;
    }

    container.innerHTML = cameras
      .map((cam) => {
        const a = cam.assessment;
        const caps = (a && a.capabilities) || {};
        const profiles = (a && a.profiles) || [];
        const isStreaming = Boolean(activeStreams[cam.device_id]);

        const capBadges = [
          `<span class="badge ${cam.online ? "badge-ok" : "badge-error"}">${
            cam.online ? "Online" : "Offline"
          }</span>`,
          `<span class="badge badge-blue">${escapeHtml(cam.cloud_type || "cpplus")}</span>`,
        ];
        if (caps.has_hevc || (a && a.hevc_datachannel_supported)) {
          capBadges.push(`<span class="badge badge-ok">2K HEVC fMP4 DataChannel</span>`);
        }
        if (caps.supports_ptz || (a && a.supports_ptz)) {
          capBadges.push(`<span class="badge badge-blue">PTZ Motor</span>`);
        }
        if (caps.support_clarity) {
          capBadges.push(`<span class="badge badge-blue">312 Clarity</span>`);
        }
        if (caps.is_speaker) {
          capBadges.push(`<span class="badge badge-blue">2-Way Audio</span>`);
        }

        const verdictClass = !a
          ? ""
          : a.ai_verdict === "READY_MAIN" || a.hevc_datachannel_supported
          ? "ok"
          : a.ai_verdict === "FALLBACK_SUB"
          ? "warn"
          : "err";

        const verdictText = !a
          ? "Click Probe RTC to inspect video profiles & capability bitmasks."
          : a.hevc_datachannel_supported
          ? `${a.ai_verdict_detail} Probe Studio also unlocks full 2K HEVC via fmp4Stream DataChannel.`
          : a.ai_verdict_detail;

        const profileRows = profiles
          .map(
            (p) => `<tr>
              <td class="mono">${escapeHtml(p.name)}</td>
              <td class="mono">${escapeHtml(p.width)}x${escapeHtml(p.height)}</td>
              <td><span class="badge ${p.codec === "H264" ? "badge-ok" : "badge-blue"}">${escapeHtml(
              p.codec
            )}</span></td>
              <td class="mono">${escapeHtml(p.codec === "HEVC" ? "fmp4Stream DC" : "RTP video")}</td>
            </tr>`
          )
          .join("");

        return `
          <article class="card cam-card" data-cam-card="${escapeHtml(cam.device_id)}">
            <div class="panel-head" style="margin-bottom:0;">
              <div>
                <h3 class="panel-title">${escapeHtml(cam.name || cam.device_id)}</h3>
                <p class="panel-sub mono">${escapeHtml(cam.device_id)}</p>
              </div>
              <div class="btn-row">
                <button type="button" class="btn btn-secondary btn-sm" data-action="probe-cam" data-dev="${escapeHtml(
                  cam.device_id
                )}">Probe RTC</button>
                <button type="button" class="btn btn-ghost btn-sm" data-action="hist-cam" data-dev="${escapeHtml(
                  cam.device_id
                )}">Past Days</button>
              </div>
            </div>

            <div class="cam-meta">${capBadges.join("")}</div>

            <div class="verdict-box ${verdictClass}">${escapeHtml(verdictText)}</div>

            ${
              profileRows
                ? `<table class="profile-table">
                    <thead><tr><th>Profile</th><th>Geometry</th><th>Codec</th><th>Transport</th></tr></thead>
                    <tbody>${profileRows}</tbody>
                   </table>`
                : ""
            }

            <div class="btn-row" style="margin-top:auto;">
              <button type="button" class="btn ${
                isStreaming ? "btn-secondary" : "btn-primary"
              } btn-sm" ${!cam.online ? "disabled" : ""} data-action="start-cam" data-dev="${escapeHtml(
          cam.device_id
        )}" data-profile="main">${isStreaming ? "Restart Main Stream" : "Start Main Stream"}</button>
              <button type="button" class="btn btn-secondary btn-sm" ${
                !cam.online ? "disabled" : ""
              } data-action="start-cam" data-dev="${escapeHtml(
          cam.device_id
        )}" data-profile="sub">Start Sub (360p)</button>
              ${
                isStreaming
                  ? `<button type="button" class="btn btn-danger-ghost btn-sm" data-action="stop-cam" data-dev="${escapeHtml(
                      cam.device_id
                    )}">Stop</button>`
                  : ""
              }
            </div>
          </article>`;
      })
      .join("");
  }

  // ------------------------------------------------------------------
  // Live Streams (reconciled in-place so MJPEG img never flickers)
  // ------------------------------------------------------------------
  function syncStreams(snap) {
    const container = $("#streams-container");
    const streams = snap.streams || {};
    const cams = (snap.discovery && snap.discovery.cameras) || [];
    const camMap = Object.fromEntries(cams.map((c) => [c.device_id, c]));
    const activeIds = Object.keys(streams);

    if (!activeIds.length) {
      container.innerHTML = `<div class="empty-state">No active streams yet. Start any online camera above.</div>`;
      return;
    }

    // Remove placeholder or dead stream cards
    const empty = container.querySelector(".empty-state");
    if (empty) empty.remove();
    $$("[data-stream-card]", container).forEach((el) => {
      if (!streams[el.dataset.streamCard]) el.remove();
    });

    for (const devId of activeIds) {
      const s = streams[devId];
      let card = container.querySelector(`[data-stream-card="${CSS.escape(devId)}"]`);
      if (!card) {
        card = buildStreamCardElement(devId, s, camMap[devId]);
        container.appendChild(card);
      }
      updateStreamCardTelemetry(card, s, camMap[devId]);
    }
  }

  function buildStreamCardElement(devId, s, camMeta) {
    const assessment = camMeta && camMeta.assessment;
    const caps = (assessment && assessment.capabilities) || (s.stats && s.stats.capabilities) || {};
    const supportsPtz = Boolean(caps.supports_ptz || (assessment && assessment.supports_ptz));
    const supportsSpeaker = Boolean(caps.is_speaker);

    const article = document.createElement("article");
    article.className = "card stream-card";
    article.dataset.streamCard = devId;
    article.dataset.startedAt = s.started_at || "";
    article.innerHTML = `
      <div class="panel-head" style="margin-bottom:0;">
        <div>
          <h3 class="panel-title">${escapeHtml(s.camera_name || devId)}</h3>
          <p class="panel-sub mono" data-role="subline"></p>
        </div>
        <div class="btn-row">
          <button type="button" class="btn btn-secondary btn-sm" data-stream-act="snapshot" data-dev="${escapeHtml(
            devId
          )}">Save PNG</button>
          <button type="button" class="btn btn-danger-ghost btn-sm" data-stream-act="stop" data-dev="${escapeHtml(
            devId
          )}">Stop Stream</button>
        </div>
      </div>

      <div class="video-box">
        <img src="/api/cameras/${encodeURIComponent(devId)}/stream.mjpg?ts=${Date.now()}" alt="${escapeHtml(
      s.camera_name || devId
    )} live MJPEG feed" />
        <div class="video-hud">
          <span class="hud-pill" data-role="hud-left">Connecting...</span>
          <span class="hud-pill" data-role="hud-rec" hidden>
            <span class="rec-dot" aria-hidden="true"></span>
            <span data-role="hud-rec-txt">REC</span>
          </span>
          <span class="hud-pill" data-role="hud-right">-- fps</span>
        </div>
      </div>

      <div class="telemetry-strip">
        <div class="t-cell"><span>Resolution</span><strong class="mono" data-role="t-res">--</strong></div>
        <div class="t-cell"><span>Measured / Cap FPS</span><strong class="mono" data-role="t-fps">--</strong></div>
        <div class="t-cell"><span>Bitrate / RTT</span><strong class="mono" data-role="t-net">--</strong></div>
        <div class="t-cell"><span>ICE Path</span><strong class="mono" data-role="t-ice">--</strong></div>
      </div>

      <div class="stream-controls-bar">
        <label class="field-group">
          <span>Live FPS Cap</span>
          <select class="select" data-stream-act="fps-select" data-dev="${escapeHtml(devId)}">
            <option value="0">Native camera rate</option>
            <option value="15">15 fps</option>
            <option value="10">10 fps</option>
            <option value="5">5 fps</option>
            <option value="2">2 fps</option>
            <option value="1">1 fps</option>
            <option value="0.5">0.5 fps</option>
          </select>
        </label>

        <div class="btn-row">
          <button type="button" class="btn btn-cta btn-sm" data-stream-act="boost-hd" data-dev="${escapeHtml(
            devId
          )}">Boost HD (30s)</button>
          <button type="button" class="btn btn-secondary btn-sm" data-stream-act="clarity-hd" data-dev="${escapeHtml(
            devId
          )}">HD Main</button>
          <button type="button" class="btn btn-secondary btn-sm" data-stream-act="clarity-sd" data-dev="${escapeHtml(
            devId
          )}">SD 360p</button>
          <button type="button" class="btn btn-ghost btn-sm" data-stream-act="vision-overlay" data-overlay="0" data-dev="${escapeHtml(
            devId
          )}">AI Boxes: Off</button>
          <button type="button" class="btn btn-ghost btn-sm" data-stream-act="after-hours" data-afterhours="0" data-dev="${escapeHtml(
            devId
          )}">After-Hours: Off</button>
          ${
            supportsSpeaker
              ? `<button type="button" class="btn btn-ghost btn-sm" data-stream-act="speaker-toggle" data-speaker="0" data-dev="${escapeHtml(
                  devId
                )}">Speaker: Off</button>`
              : ""
          }
        </div>
      </div>

      <div class="vision-bar">
        <div>
          <strong class="mono" data-role="vis-head">AI Vision 2.0 fps · Warming up...</strong>
          <div class="mono" style="font-size:0.72rem;color:var(--text-secondary);" data-role="vis-sub">Waiting for first scored frame</div>
        </div>
        <div class="btn-row">
          <button type="button" class="btn btn-cta btn-sm" data-stream-act="flush-preroll" data-dev="${escapeHtml(
            devId
          )}">Save 30s Pre-Roll</button>
        </div>
      </div>

      <div class="vision-strip">
        <div class="t-cell"><span>People / Queue</span><strong class="mono" data-role="v-people">--</strong></div>
        <div class="t-cell"><span>Lighting (Luma)</span><strong class="mono" data-role="v-luma">--</strong></div>
        <div class="t-cell"><span>30s RAM Ring</span><strong class="mono" data-role="v-ring">--</strong></div>
        <div class="t-cell"><span>Watchdog / Alerts</span><strong class="mono" data-role="v-watch">--</strong></div>
      </div>

      <div class="chunk-progress-box">
        <div class="chunk-progress-head">
          <span class="mono" data-role="rec-label">Chunk Recorder: Idle (configured 15m segments)</span>
          <div class="btn-row">
            <button type="button" class="btn btn-cta btn-sm" data-stream-act="rec-start" data-dev="${escapeHtml(
              devId
            )}">Record Chunk</button>
            <button type="button" class="btn btn-secondary btn-sm" data-stream-act="rec-pause" data-dev="${escapeHtml(
              devId
            )}" hidden>Pause</button>
            <button type="button" class="btn btn-secondary btn-sm" data-stream-act="rec-rotate" data-dev="${escapeHtml(
              devId
            )}" hidden>Rotate</button>
            <button type="button" class="btn btn-danger-ghost btn-sm" data-stream-act="rec-stop" data-dev="${escapeHtml(
              devId
            )}" hidden>Stop &amp; Seal</button>
          </div>
        </div>
        <div class="progress-track">
          <div class="chunk-fill" data-role="rec-bar" style="width: 0%"></div>
        </div>
      </div>

      ${
        supportsPtz
          ? `<div class="ptz-wrap">
              <div>
                <strong style="font-size:0.82rem;">PTZ Camera Control</strong>
                <div style="font-size:0.75rem;color:var(--text-secondary);">Press &amp; hold or tap; auto-stops safely after 0.8s.</div>
              </div>
              <div class="ptz-grid" role="group" aria-label="PTZ Directional Controls">
                <button type="button" class="ptz-btn" data-ptz="LEFT_UP" data-dev="${escapeHtml(devId)}" title="Up Left" aria-label="Pan Up Left">&#8598;</button>
                <button type="button" class="ptz-btn" data-ptz="UP" data-dev="${escapeHtml(devId)}" title="Tilt Up" aria-label="Tilt Up">&#8593;</button>
                <button type="button" class="ptz-btn" data-ptz="RIGHT_UP" data-dev="${escapeHtml(devId)}" title="Up Right" aria-label="Pan Up Right">&#8599;</button>
                <button type="button" class="ptz-btn" data-ptz="LEFT" data-dev="${escapeHtml(devId)}" title="Pan Left" aria-label="Pan Left">&#8592;</button>
                <button type="button" class="ptz-btn stop-btn" data-ptz-stop="1" data-dev="${escapeHtml(devId)}" title="Stop PTZ" aria-label="Stop PTZ">&#9632;</button>
                <button type="button" class="ptz-btn" data-ptz="RIGHT" data-dev="${escapeHtml(devId)}" title="Pan Right" aria-label="Pan Right">&#8594;</button>
                <button type="button" class="ptz-btn" data-ptz="LEFT_DOWN" data-dev="${escapeHtml(devId)}" title="Down Left" aria-label="Pan Down Left">&#8601;</button>
                <button type="button" class="ptz-btn" data-ptz="DOWN" data-dev="${escapeHtml(devId)}" title="Tilt Down" aria-label="Tilt Down">&#8595;</button>
                <button type="button" class="ptz-btn" data-ptz="RIGHT_DOWN" data-dev="${escapeHtml(devId)}" title="Down Right" aria-label="Pan Down Right">&#8600;</button>
              </div>
            </div>`
          : ""
      }
    `;
    return article;
  }

  function updateStreamCardTelemetry(card, s) {
    const img = card.querySelector(".video-box img");
    const overlayBtn = card.querySelector('[data-stream-act="vision-overlay"]');
    const overlayOn = overlayBtn && overlayBtn.dataset.overlay === "1";
    if (img && overlayOn) {
      img.src = `/api/cameras/${encodeURIComponent(s.device_id)}/vision/snapshot.jpg?ts=${Date.now()}`;
    } else if (img && s.started_at && card.dataset.startedAt !== s.started_at) {
      card.dataset.startedAt = s.started_at;
      img.src = `/api/cameras/${encodeURIComponent(s.device_id)}/stream.mjpg?ts=${Date.now()}`;
    }
    const stats = s.stats || {};
    const shape = s.opencv_shape;
    const resStr = shape ? `${shape[1]}x${shape[0]}` : s.resolved_profile ? `${s.resolved_profile.width}x${s.resolved_profile.height}` : "--";
    const codec = (s.resolved_profile && s.resolved_profile.codec) || "H264";
    const capText = s.target_fps > 0 ? `${s.target_fps} fps` : "Native";
    const rtt = s.webrtc_stats && s.webrtc_stats.rtt_ms != null ? `${s.webrtc_stats.rtt_ms}ms` : "--";

    card.querySelector('[data-role="subline"]').textContent =
      `${s.device_id} · ${codec} · uptime ${s.uptime_s}s · frames=${s.frame_seq} (raw=${s.raw_frames_received ?? s.frame_seq})`;
    const statusTxt =
      s.status === "reconnecting"
        ? `RECONNECTING (#${s.watchdog_reconnects || 1})...`
        : `${s.is_replay ? "REPLAY " : ""}${s.status.toUpperCase()} · ${resStr} ${codec}`;
    card.querySelector('[data-role="hud-left"]').textContent = statusTxt;
    const isZcNoDecode = Boolean(s.recorder && s.recorder.zero_copy && s.live_fps === 0);
    card.querySelector('[data-role="hud-right"]').textContent = isZcNoDecode ? "Zero-Copy" : `${s.live_fps} fps`;

    card.querySelector('[data-role="t-res"]').textContent = `${resStr} (${codec})`;
    card.querySelector('[data-role="t-fps"]').textContent = `${s.live_fps} / ${capText}`;
    card.querySelector('[data-role="t-net"]').textContent = `${s.bitrate_kbps ?? 0} kbps / ${rtt}`;
    const sp = s.ice_path && s.ice_path.selected_pair;
    const iceBase = (s.ice_path && s.ice_path.path) || "--";
    const pairDesc = sp ? ` · ${sp.local_type || "?"}↔${sp.remote_type || "?"}` : "";
    const modeTag = s.ice_mode === "no_relay" ? " [Zero-TURN]" : s.ice_mode === "relay" ? " [Relay]" : "";
    card.querySelector('[data-role="t-ice"]').textContent = `${iceBase}${pairDesc}${modeTag}`;

    const fpsSel = card.querySelector('[data-stream-act="fps-select"]');
    if (fpsSel && document.activeElement !== fpsSel) {
      fpsSel.value = String(s.target_fps || 0);
    }

    // Recorder live progress bar & controls
    const rec = s.recorder;
    const hudRec = card.querySelector('[data-role="hud-rec"]');
    const recLabel = card.querySelector('[data-role="rec-label"]');
    const recBar = card.querySelector('[data-role="rec-bar"]');
    const btnStart = card.querySelector('[data-stream-act="rec-start"]');
    const btnPause = card.querySelector('[data-stream-act="rec-pause"]');
    const btnRotate = card.querySelector('[data-stream-act="rec-rotate"]');
    const btnStop = card.querySelector('[data-stream-act="rec-stop"]');

    if (rec && rec.state !== "stopped") {
      const ac = rec.active_chunk;
      const chunkSec = (rec.policy && rec.policy.chunk_seconds) || 900;
      const elapsed = ac ? ac.elapsed_s : 0;
      const pct = Math.min(100, (elapsed / Math.max(1, chunkSec)) * 100);
      const modeTag = rec.zero_copy ? "Zero-Copy c:v copy" : `${rec.policy.target_fps}fps H.264`;
      recBar.style.width = `${pct.toFixed(1)}%`;
      hudRec.hidden = rec.state === "paused";
      card.querySelector('[data-role="hud-rec-txt"]').textContent = `REC #${ac ? ac.seq : "-"} ${fmtDuration(elapsed)}`;
      recLabel.textContent =
        rec.state === "paused"
          ? `Paused (${modeTag}) · completed ${rec.chunks_completed} chunk(s)`
          : ac
          ? `Recording ${ac.filename} (${modeTag}) · ${fmtDuration(elapsed)} / ${fmtDuration(chunkSec)} · ${ac.frames_written}f`
          : `Recording starting (${modeTag})...`;

      btnStart.hidden = true;
      btnPause.hidden = false;
      btnPause.textContent = rec.state === "paused" ? "Resume" : "Pause";
      btnPause.dataset.paused = rec.state === "paused" ? "0" : "1";
      btnRotate.hidden = false;
      btnStop.hidden = false;
    } else {
      hudRec.hidden = true;
      recBar.style.width = "0%";
      recLabel.textContent = "Chunk Recorder: Idle (configured fragmented-MP4 chunks)";
      btnStart.hidden = false;
      btnPause.hidden = true;
      btnRotate.hidden = true;
      btnStop.hidden = true;
    }

    // Phase 1 Vision + 30s Zero-Copy Ring Buffer + Watchdog telemetry
    const vis = s.vision || {};
    const vLatest = vis.latest || null;
    const vCfg = vis.config || {};
    const ring = s.ring_buffer || {};
    const ahBtn = card.querySelector('[data-stream-act="after-hours"]');
    if (ahBtn) {
      ahBtn.dataset.afterhours = vCfg.after_hours_mode ? "1" : "0";
      ahBtn.textContent = `After-Hours: ${vCfg.after_hours_mode ? "ON" : "Off"}`;
    }
    const visHead = card.querySelector('[data-role="vis-head"]');
    const visSub = card.querySelector('[data-role="vis-sub"]');
    if (visHead && visSub) {
      const mName = (vis.model && vis.model.model_name) || "yolov8n";
      const inf = vLatest ? `${vLatest.inference_ms}ms` : "--";
      visHead.textContent = `AI ${vCfg.target_fps || 2} fps · ${mName} (${inf}) · Scored ${vis.frames_scored || 0}f`;
      const objs = vLatest && vLatest.objects ? JSON.stringify(vLatest.objects) : "none";
      const alerts = (vLatest && vLatest.active_alerts && vLatest.active_alerts.length)
        ? `ACTIVE ALERTS: ${vLatest.active_alerts.join(", ")}`
        : "No active alerts";
      visSub.textContent = `Objects: ${objs} · ${alerts}`;
    }
    const elPeople = card.querySelector('[data-role="v-people"]');
    const elLuma = card.querySelector('[data-role="v-luma"]');
    const elRing = card.querySelector('[data-role="v-ring"]');
    const elWatch = card.querySelector('[data-role="v-watch"]');
    if (elPeople) elPeople.textContent = vLatest ? `${vLatest.people_count} (${vLatest.counter_staffed ? "Staffed" : "Empty"})` : "--";
    if (elLuma) elLuma.textContent = vLatest ? `${vLatest.lights_on ? "ON" : "DARK"} (${vLatest.mean_luma})` : "--";
    if (elRing) elRing.textContent = ring.mode === "zero_copy_fmp4"
      ? `c:v copy · ${ring.segment_count}g · ${fmtBytes(ring.buffered_bytes)}`
      : ring.mode === "decoded_frame_ring"
      ? `H264 · ${ring.buffered_frames}f`
      : "Empty";
    if (elWatch) {
      const hb = s.hd_boost || {};
      const hbTxt = hb.active ? ` · BOOST ${hb.strategy} ${hb.remaining_s}s` : "";
      elWatch.textContent = `${s.auto_watchdog ? "Armed" : "Off"} (${s.watchdog_reconnects || 0} recon · ${(vis.recent_alerts || []).length} al${hbTxt})`;
    }
    const boostBtn = card.querySelector('[data-stream-act="boost-hd"]');
    if (boostBtn) {
      const hb = s.hd_boost || {};
      boostBtn.textContent = hb.active ? `Boosted ${hb.remaining_s}s` : "Boost HD (30s)";
    }
  }

  // ------------------------------------------------------------------
  // Chunked Vault & Policy
  // ------------------------------------------------------------------
  function renderVault(snap) {
    const rec = snap.recorder || {};
    const pol = rec.policy || {};
    const vault = rec.vault || {};
    const chain = rec.chain || null;

    // Sync policy fields only if not actively typing in them
    if (document.activeElement !== $("#policy-chunk-seconds") && pol.chunk_seconds) {
      const sel = $("#policy-chunk-seconds");
      if (Array.from(sel.options).some((o) => Number(o.value) === Number(pol.chunk_seconds))) {
        sel.value = String(pol.chunk_seconds);
      }
    }
    if (document.activeElement !== $("#policy-fps") && pol.target_fps) {
      $("#policy-fps").value = String(pol.target_fps);
    }
    if (document.activeElement !== $("#policy-max-mb") && pol.max_total_mb) {
      $("#policy-max-mb").value = String(pol.max_total_mb);
    }
    if (document.activeElement !== $("#policy-max-hours") && pol.max_age_hours) {
      $("#policy-max-hours").value = String(pol.max_age_hours);
    }
    if (document.activeElement !== $("#policy-encrypt") && $("#policy-encrypt")) {
      $("#policy-encrypt").checked = Boolean(pol.encrypt_at_rest);
    }

    const chainBadge = $("#vault-chain-badge");
    if (chainBadge && chain) {
      if (chain.intact) {
        chainBadge.className = "badge badge-ok";
        chainBadge.textContent = `Chain: Verified (${chain.verified_chunks || 0}/${chain.total_chunks || 0})`;
      } else {
        const issues = (chain.tampered_files?.length || 0) + (chain.broken_links?.length || 0);
        chainBadge.className = "badge badge-err";
        chainBadge.textContent = `Chain: TAMPER/GAP (${issues})`;
      }
    }

    const usedMb = Number(vault.total_mb || 0);
    const maxMb = Number(pol.max_total_mb || 2048);
    const pct = Math.min(100, (usedMb / Math.max(1, maxMb)) * 100);
    $("#vault-usage-nums").textContent = `${usedMb} / ${maxMb} MB (${pct.toFixed(1)}%)`;
    $("#vault-usage-bar").style.width = `${pct.toFixed(1)}%`;

    const chunks = vault.chunks || [];
    const wrap = $("#vault-table-wrap");
    if (!chunks.length) {
      wrap.innerHTML = `<div class="empty-state">No sealed recording chunks yet. Start a live stream and click Record Chunk.</div>`;
      return;
    }

    const rows = chunks
      .map((c) => {
        const res = c.width && c.height ? `${c.width}x${c.height}` : "--";
        const shaShort = c.sha256 ? `${c.sha256.slice(0, 12)}...` : "--";
        const chainShort = c.chain_hash ? `link ${c.chain_hash.slice(0, 10)}...` : "unlinked";
        const encBadge = c.encrypted ? ` <span class="badge badge-blue">AES-256-GCM</span>` : "";
        return `<tr>
          <td><strong>${escapeHtml(c.camera_name || c.device_id)}</strong><div class="mono" style="font-size:0.72rem;color:var(--text-secondary);">${escapeHtml(
          c.date
        )}</div></td>
          <td class="mono">${escapeHtml(c.filename)}<div style="margin-top:3px;"><span class="badge badge-ok">${
          c.zero_copy ? "zero-copy c:v copy" : "frag-MP4"
        }</span> <span class="badge badge-blue">${escapeHtml(c.trigger || "chunk")}</span>${encBadge} <span class="badge badge-muted">0600</span></div></td>
          <td class="mono">${escapeHtml(res)} · ${escapeHtml(c.profile)}</td>
          <td class="mono">${escapeHtml(fmtDuration(c.duration_s))} · ${escapeHtml(c.frames)}f @ ${escapeHtml(
          c.target_fps
        )} fps</td>
          <td class="mono">${escapeHtml(fmtBytes(c.bytes))}</td>
          <td class="mono" title="SHA-256: ${escapeHtml(c.sha256 || "")}\nChain: ${escapeHtml(c.chain_hash || "")}">${escapeHtml(shaShort)}<div style="font-size:0.7rem;color:var(--text-secondary);">${escapeHtml(chainShort)}</div></td>
          <td>
            <div class="btn-row">
              <button type="button" class="btn btn-primary btn-sm" data-vault-play="${escapeHtml(
                c.play_url
              )}" data-vault-title="${escapeHtml(c.camera_name || c.device_id)} · ${escapeHtml(
          c.filename
        )}" data-vault-dl="${escapeHtml(c.download_url)}">Play</button>
              <a class="btn btn-secondary btn-sm" href="${escapeHtml(c.download_url)}" download>Download</a>
              <button type="button" class="btn btn-danger-ghost btn-sm" data-vault-del="${escapeHtml(
                c.device_id
              )}|${escapeHtml(c.date)}|${escapeHtml(c.filename)}">Delete</button>
            </div>
          </td>
        </tr>`;
      })
      .join("");

    wrap.innerHTML = `<div class="table-scroll">
      <table class="data-table">
        <thead>
          <tr>
            <th>Camera / Date</th>
            <th>Chunk File &amp; Protection</th>
            <th>Geometry</th>
            <th>Duration / Frames</th>
            <th>Size</th>
            <th>SHA-256</th>
            <th>Actions</th>
          </tr>
        </thead>
        <tbody>${rows}</tbody>
      </table>
    </div>`;
  }

  // ------------------------------------------------------------------
  // Past-Days Explorer
  // ------------------------------------------------------------------
  function renderHistory(snap) {
    const dev = state.selectedHistoryDev || $("#history-camera").value;
    const histMap = snap.history || {};
    const rep = dev ? histMap[dev] : null;
    const wrap = $("#history-results");
    if (!rep) return;

    const sdStorage = rep.sd_storage || null;
    const sdMqtt = rep.sd_mqtt || {};
    const jarvisSd = rep.jarvis_sd || {};
    const jarvisData = jarvisSd.data || {};
    const jarvisClips = Array.isArray(jarvisData.clips) ? jarvisData.clips : [];
    const jarvisCount = jarvisData.clip_count ?? jarvisClips.length;
    const cloudDates = rep.cloud_dates || {};
    const cloudVideos = rep.cloud_videos || {};
    const cloudEvents = rep.cloud_events || {};
    const messages = rep.messages || {};
    const files = sdMqtt.files || [];

    const renderClipRows = (list, limit = 80) =>
      `<div style="max-height:260px;overflow-y:auto;padding-right:4px;">${list
        .slice()
        .reverse()
        .slice(0, limit)
        .map((c) => {
          const st = c.st ?? c.startTime;
          const ed = c.ed ?? c.endTime ?? st;
          return `<div style="display:flex;justify-content:space-between;align-items:center;gap:8px;padding:6px 0;border-top:1px solid var(--border);">
            <div style="min-width:0;">
              <div class="mono" style="font-size:0.78rem;color:var(--text-primary);font-weight:600;">${escapeHtml(
                fmtUnixRange(st, ed)
              )}</div>
              <div class="mono" style="font-size:0.69rem;color:var(--text-muted);">unix ${escapeHtml(st)} .. ${escapeHtml(ed)}</div>
            </div>
            ${
              st && ed
                ? `<button type="button" class="btn btn-cta btn-sm" data-sd-replay="${escapeHtml(
                    rep.device_id
                  )}|${escapeHtml(st)}|${escapeHtml(ed)}">Play SD Clip</button>`
                : ""
            }
          </div>`;
        })
        .join("")}</div>`;

    const storageCardHtml = sdStorage
      ? `<div class="history-card" style="grid-column:1 / -1;">
          <div class="history-card-head">
            <span>Camera MicroSD Card Health (dp109 / dp110 / dp150)</span>
            <span class="badge ${sdStorage.status_code === 1 ? "badge-ok" : "badge-warn"}">${
          sdStorage.status_code === 1 ? "Mounted / Normal" : `Status dp110=${escapeHtml(sdStorage.status_code ?? "--")}`
        }</span>
          </div>
          <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:8px;font-size:0.8rem;">
            <span class="mono">Total: <strong>${escapeHtml(sdStorage.total_gb ?? "--")} GB</strong> · Used: <strong>${escapeHtml(
          sdStorage.used_gb ?? "--"
        )} GB</strong> (${escapeHtml(sdStorage.used_pct ?? "--")}%) · Free: <strong>${escapeHtml(
          sdStorage.free_gb ?? "--"
        )} GB</strong></span>
            <span class="mono" style="color:var(--text-secondary);">Auto Record: ${
              sdStorage.record_enabled ? "ON (Loop)" : "OFF"
            } · Mode dp151=${escapeHtml(sdStorage.record_mode ?? "--")}</span>
          </div>
          <div class="chunk-progress-track" style="height:6px;background:var(--bg-surface);border-radius:999px;overflow:hidden;">
            <div style="height:100%;width:${Math.min(100, Number(sdStorage.used_pct || 0)).toFixed(
              1
            )}%;background:linear-gradient(90deg, var(--blue-bright), var(--teal));"></div>
          </div>
        </div>`
      : "";

    const jarvisClipList = jarvisClips.length
      ? `<div class="mono" style="font-size:0.74rem;color:var(--text-muted);">Date: ${escapeHtml(
          rep.date
        )} · Showing newest ${Math.min(80, jarvisClips.length)} of ${escapeHtml(jarvisCount)} SD clip(s)</div>${renderClipRows(
          jarvisClips,
          80
        )}`
      : `<div style="font-size:0.78rem;color:var(--text-secondary);">${escapeHtml(
          jarvisData.detail || jarvisSd.error || "No SD clips returned for this date."
        )}</div>`;

    const sdClipList = files.length
      ? renderClipRows(files, 12)
      : `<div style="font-size:0.78rem;color:var(--text-secondary);">${escapeHtml(
          sdMqtt.detail || sdMqtt.error || "No SD recordings returned."
        )}</div>`;

    wrap.innerHTML = `<div class="history-grid">
      ${storageCardHtml}
      <div class="history-card" style="grid-column:1 / -1;">
        <div class="history-card-head">
          <span>Jarvis WebRTC SD Recordings (/api/jarvis/sd/allocate + /list)</span>
          <span class="badge ${jarvisSd.ok ? "badge-ok" : "badge-warn"}">${
            jarvisSd.ok ? `${escapeHtml(jarvisCount)} clips` : "Unavailable"
          }</span>
        </div>
        ${jarvisClipList}
      </div>

      <div class="history-card">
        <div class="history-card-head">
          <span>Camera MicroSD (MQTT 312 recordQueryByDay)</span>
          <span class="badge ${sdMqtt.supported ? "badge-ok" : "badge-warn"}">resCode=${escapeHtml(
            sdMqtt.res_code ?? "--"
          )}</span>
        </div>
        <div class="mono" style="font-size:0.74rem;color:var(--text-muted);">Date: ${escapeHtml(rep.date)} · Pages: ${escapeHtml(
      sdMqtt.pages ?? 0
    )}</div>
        ${sdClipList}
      </div>

      <div class="history-card">
        <div class="history-card-head">
          <span>Cloud Storage (/cloud/date/list &amp; /video/list)</span>
          <span class="badge ${cloudDates.ok ? "badge-ok" : "badge-warn"}">${
            cloudDates.ok ? "Active" : "No Cloud Plan / HTTP 501"
          }</span>
        </div>
        <pre class="code-box mono" style="max-height:140px;">${escapeHtml(
          JSON.stringify({ dates: cloudDates, videos: cloudVideos }, null, 2)
        )}</pre>
      </div>

      <div class="history-card">
        <div class="history-card-head">
          <span>Cloud AI Events &amp; Alert Messages</span>
          <span class="badge ${messages.ok ? "badge-ok" : "badge-muted"}">${
            messages.ok ? "Available" : "Gated"
          }</span>
        </div>
        <pre class="code-box mono" style="max-height:140px;">${escapeHtml(
          JSON.stringify({ events: cloudEvents, messages }, null, 2)
        )}</pre>
      </div>
    </div>`;
  }

  // ------------------------------------------------------------------
  // Diagnostics Drawer
  // ------------------------------------------------------------------
  function renderDiagnostics(snap) {
    const timeline = $("#timeline-list");
    const events = snap.events || [];
    timeline.innerHTML = events
      .slice()
      .reverse()
      .map(
        (ev) => `<li class="timeline-item lvl-${escapeHtml(ev.level || "info")}">
          <span class="mono" style="color:var(--text-muted);">${escapeHtml(
            (ev.ts || "").replace("T", " ").slice(0, 19)
          )}</span>
          <span class="timeline-stage">${escapeHtml(ev.stage || "sys")}</span>
          <span>${escapeHtml(ev.message || "")}${
          ev.details ? ` <code class="mono" style="color:var(--text-secondary);">${escapeHtml(JSON.stringify(ev.details))}</code>` : ""
        }</span>
        </li>`
      )
      .join("");

    const cams = (snap.discovery && snap.discovery.cameras) || [];
    const rtcOut = {};
    for (const c of cams) {
      if (c.raw_rtc_redacted) rtcOut[c.device_id] = c.raw_rtc_redacted;
    }
    if (Object.keys(rtcOut).length) {
      $("#raw-rtc-pre").textContent = JSON.stringify(rtcOut, null, 2);
    }

    $("#env-pre").textContent = JSON.stringify(
      { environment: snap.environment, mqtt: snap.mqtt, recorder_policy: snap.recorder?.policy },
      null,
      2
    );

    $("#proto-matrix-pre").textContent = JSON.stringify(
      {
        webrtc_signaling: {
          config: "/api/customized/rtc/config (V3 pv=2.2) & /api/jarvis/config",
          v4_status: "/api/jarvis/configV4 -> HTTP 500 on this tenant (V3 active)",
          mqtt_broker: "wss://m1-cube.cppluscloud.com:443/mqtt (user web_{msid})",
          topics: { sub: "/av/u/{msid}", pub: "/av/moto/{motoId}/u/{devId}", wakeup: "m/w/{devId}" },
          h264_main_fix: "Send MQTT 312 type='resolution' {mode:'webrtc', cmdValue:0} to lock 1920x1080",
          hevc_2k_pipeline: "Create DataChannel 'fmp4Stream', send 'start', reassemble 4-byte [segHi,segLo,tot,idx] ISO-BMFF fragments -> PyAV HEVC",
        },
        fps_control: {
          upstream_protocol: "Camera firmware sets native rate (~14-28 fps); no remote setFPS RPC exists in web portal",
          downstream_control: "Hybrid PTS/wall-clock FpsRateLimiter dynamically throttles live MJPEG & recording FPS cleanly",
        },
        chunk_vault_security: {
          format: "Fragmented MP4 (movflags=frag_keyframe+empty_moov+default_base_moof) prevents crash data loss",
          atomicity: "Writes to .part.mp4 -> fsync -> atomic os.replace -> SHA-256 redacted sidecar",
          isolation: "Vault dir 0700, chunk files 0600, strict device/filename regex anti-traversal, 127.0.0.1 bind only, FIFO + TTL ring eviction",
        },
        past_days_archives: [
          "MQTT 312 recordQueryByDay (H.264 SD card)",
          "POST /api/jarvis/sd/list + /sd/allocate + /sd/play + /sd/status + /sd/close (HEVC SD)",
          "POST /api/cloud/date/list + /customized/video/list + /customized/cloud/url + /jarvis/hls/key (Cloud HLS)",
          "POST /api/playback/message/list + /customized/range/url + /cloud/event (Alerts & AI)",
        ],
      },
      null,
      2
    );
  }

  function renderDigests(snap) {
    const dSec = snap.digests || {};
    const sched = dSec.schedule || {};
    const recent = dSec.recent || [];
    const elOpen = $("#digest-sched-open");
    const elClose = $("#digest-sched-close");
    const elEn = $("#digest-sched-enabled");
    if (elEn && document.activeElement !== elEn) elEn.checked = Boolean(sched.enabled);
    if (elOpen && document.activeElement !== elOpen && sched.opening_hhmm) elOpen.value = sched.opening_hhmm;
    if (elClose && document.activeElement !== elClose && sched.closing_hhmm) elClose.value = sched.closing_hhmm;

    const metaEl = $("#digest-meta");
    const grid = $("#digest-grid");
    if (!grid) return;
    if (!recent.length) {
      if (metaEl) metaEl.textContent = "No digest generated yet";
      return;
    }
    const latest = recent[0];
    const sum = latest.summary || {};
    if (metaEl) {
      metaEl.textContent = `${latest.kind.toUpperCase()} (${latest.generated_local || latest.generated_at}) · READY=${
        sum.ready_count || 0
      } · ATTN=${sum.attention_count || 0} · OFF=${sum.offline_count || 0} · People=${sum.total_people_detected || 0}`;
    }
    const outlets = latest.outlets || [];
    grid.innerHTML = outlets
      .map((o) => {
        const badgeCls =
          o.verdict === "READY" ? "badge-ok" : o.verdict === "ATTENTION" ? "badge-warn" : "badge-error";
        const vis = o.vision || {};
        const sd = o.sd_storage || {};
        const ice = o.ice_path || {};
        const imgHtml = o.snapshot_url
          ? `<a href="${escapeHtml(o.snapshot_url)}" target="_blank" rel="noopener"><img class="digest-thumb" src="${escapeHtml(
              o.snapshot_url
            )}" alt="${escapeHtml(o.camera_name)} digest snapshot" /></a>`
          : `<div class="digest-thumb" style="display:grid;place-items:center;color:var(--text-muted);font-size:0.78rem;">No snapshot sampled</div>`;
        return `<article class="digest-card">
          <div class="history-card-head">
            <span>${escapeHtml(o.camera_name || o.device_id)}</span>
            <span class="badge ${badgeCls}">${escapeHtml(o.verdict)}</span>
          </div>
          ${imgHtml}
          <div class="mono" style="font-size:0.74rem;color:var(--text-secondary);">
            Lights: <strong>${vis.lights_on === undefined ? "--" : vis.lights_on ? "ON" : "DARK"}</strong> (${escapeHtml(
          vis.mean_luma ?? "--"
        )}) · People: <strong>${escapeHtml(vis.people_count ?? "--")}</strong> · Inf: ${escapeHtml(vis.inference_ms ?? "--")}ms
          </div>
          <div class="mono" style="font-size:0.73rem;color:var(--text-muted);">
            SD: ${sd.total_gb ? `${escapeHtml(sd.free_gb)}/${escapeHtml(sd.total_gb)} GB free` : "--"} · ICE: ${escapeHtml(
          ice.path || "--"
        )}
          </div>
          <div style="font-size:0.75rem;color:var(--text-secondary);">${escapeHtml((o.reasons || []).join("; "))}</div>
        </article>`;
      })
      .join("");
  }

  function renderPos(snap) {
    const pos = snap.pos || {};
    const stats = pos.stats || {};
    const settings = pos.settings || {};
    $("#pos-kpi-sales").textContent = `INR ${Number(stats.verified_sales_inr || 0).toFixed(2)}`;
    $("#pos-kpi-matched").textContent = `${stats.matched_interactions || 0} / ${stats.total_interactions || 0}`;
    $("#pos-kpi-unbilled").textContent = String(stats.unbilled_exceptions || 0);
    $("#pos-kpi-rate").textContent = `${Number(stats.exception_rate_pct || 0).toFixed(1)}%`;

    const selCam = $("#pos-camera")?.value;
    const offEl = $("#pos-clock-offset");
    if (offEl && selCam && document.activeElement !== offEl) {
      const curOff = (settings.clock_offsets_s || {})[selCam];
      if (curOff !== undefined) offEl.value = String(curOff);
    }

    const wrap = $("#pos-table-wrap");
    const items = [
      ...(pos.recent_interactions || []).map((i) => ({ ...i, _kind: "COUNTER" })),
      ...(pos.recent_orders || [])
        .filter((o) => o.status !== "MATCHED")
        .map((o) => ({ ...o, _kind: "POS_BILL" })),
    ];
    if (!items.length) {
      wrap.innerHTML = `<div class="empty-state">No POS bills or counter interactions logged yet. Ingest a POS receipt or log a test handoff above.</div>`;
      return;
    }

    const rows = items
      .slice(0, 30)
      .map((r) => {
        const st = r.status || "PENDING";
        const cls = st === "MATCHED" ? "badge-ok" : st === "UNBILLED_EXCEPTION" ? "badge-error" : "badge-warn";
        const tsIso = (r.detected_ts_iso || r.pos_ts_iso || "").replace("T", " ").slice(0, 19);
        const sdHint = r.sd_clip_hint;
        const replayBtn =
          sdHint && sdHint.st
            ? `<button type="button" class="btn btn-cta btn-sm" data-pos-sd="${escapeHtml(r.device_id)}|${escapeHtml(
                sdHint.st
              )}|${escapeHtml(sdHint.ed)}">Play SD</button>`
            : "";
        return `<tr>
          <td><span class="badge ${cls}">${escapeHtml(st)}</span><div class="mono" style="font-size:0.7rem;color:var(--text-muted);">${escapeHtml(r._kind)}</div></td>
          <td><strong>${escapeHtml(r.camera_name || r.device_id)}</strong><div class="mono" style="font-size:0.72rem;color:var(--text-secondary);">${escapeHtml(tsIso)}</div></td>
          <td class="mono">${escapeHtml(r.matched_order_id || r.order_id || "--")}</td>
          <td class="mono">${r.amount_inr != null ? `INR ${escapeHtml(r.amount_inr)}` : "--"}${r.delta_s != null ? ` (${escapeHtml(r.delta_s)}s)` : ""}</td>
          <td style="font-size:0.75rem;">${escapeHtml(r.reason || r.payment_mode || "--")} ${
          r.vault_clip_filename ? `<div class="mono" style="color:var(--teal);">${escapeHtml(r.vault_clip_filename)}</div>` : ""
        }</td>
          <td>${replayBtn}</td>
        </tr>`;
      })
      .join("");

    wrap.innerHTML = `<div class="table-scroll"><table class="data-table">
      <thead><tr><th>Status</th><th>Counter / Time</th><th>Order ID</th><th>Amount / Delta</th><th>Audit Note &amp; Evidence</th><th>Action</th></tr></thead>
      <tbody>${rows}</tbody>
    </table></div>`;
  }

  function renderShardsAndWebhook(snap) {
    const shards = snap.shards || [];
    const grid = $("#shards-grid");
    if (grid) {
      if (!shards.length) {
        grid.innerHTML = `<div class="empty-state">No account shards registered.</div>`;
      } else {
        grid.innerHTML = shards
          .map((sh) => {
            const ttl = sh.ttl_status || "UNAUTHENTICATED";
            const badgeCls =
              ttl === "HEALTHY"
                ? "badge-ok"
                : ttl === "DAY2_WARN"
                ? "badge-warn"
                : ttl === "UNAUTHENTICATED"
                ? "badge-muted"
                : "badge-error";
            const remH = sh.ttl_remaining_hours != null ? `${sh.ttl_remaining_hours}h left` : "no session";
            const qrHtml =
              sh.has_qr && sh.qr_url && sh.shard_id !== "primary"
                ? `<div style="text-align:center;"><img src="${escapeHtml(sh.qr_url)}?ts=${Date.now()}" alt="QR for ${escapeHtml(
                    sh.shard_id
                  )}" style="width:140px;height:140px;background:#fff;padding:6px;border-radius:8px;" /></div>`
                : "";
            const actions =
              sh.shard_id === "primary"
                ? `<span class="mono" style="font-size:0.72rem;color:var(--text-muted);">Managed in top Auth card</span>`
                : `<div class="btn-row">
                    <button type="button" class="btn btn-primary btn-sm" data-shard-act="qr" data-shard="${escapeHtml(sh.shard_id)}">New QR</button>
                    <button type="button" class="btn btn-secondary btn-sm" data-shard-act="restore" data-shard="${escapeHtml(sh.shard_id)}">Restore</button>
                    <button type="button" class="btn btn-danger-ghost btn-sm" data-shard-act="delete" data-shard="${escapeHtml(sh.shard_id)}">Remove</button>
                  </div>`;
            return `<article class="shard-card">
              <div class="history-card-head">
                <span>${escapeHtml(sh.shard_id)} · ${escapeHtml(sh.label || "")}</span>
                <span class="badge ${badgeCls}">${escapeHtml(ttl)}</span>
              </div>
              <div class="mono" style="font-size:0.74rem;color:var(--text-secondary);">
                Region: ${escapeHtml(sh.region)} · Cams: ${escapeHtml(sh.online_count)}/${escapeHtml(sh.camera_count)} · TTL: ${escapeHtml(remH)} · MQTT: ${
              sh.mqtt_connected ? "Up" : "Idle"
            }
              </div>
              <div style="font-size:0.75rem;color:var(--text-muted);">${escapeHtml(sh.status_text || "")}</div>
              ${qrHtml}
              ${actions}
            </article>`;
          })
          .join("");
      }
    }

    const notif = snap.notifications || {};
    const cfg = notif.config || {};
    const elEn = $("#wh-enabled");
    const elUrl = $("#wh-url");
    if (elEn && document.activeElement !== elEn) elEn.checked = Boolean(cfg.enabled);
    if (elUrl && document.activeElement !== elUrl && cfg.webhook_url) elUrl.value = cfg.webhook_url;
    const whMeta = $("#wh-meta");
    if (whMeta) {
      whMeta.textContent = `Sent: ${notif.sent_count || 0} · Failed: ${notif.failed_count || 0} · HMAC: ${
        cfg.has_signing_secret ? "ON" : "Off"
      }`;
    }
  }

  function fmtInr(num) {
    if (num == null || Number.isNaN(Number(num))) return "--";
    return `₹${Math.round(Number(num)).toLocaleString("en-IN")}`;
  }

  function renderMetrics(snap) {
    const m = snap.metrics || {};
    const net = m.network_ice || {};
    const vis = m.vision_perf || {};
    const proc = m.process || {};
    const proj = m.rollout_projection || {};
    const fl = m.fleet || {};

    const turnEl = $("#m-turn");
    const visEl = $("#m-vis-lat");
    const zcEl = $("#m-zero-copy");
    const projEl = $("#m-proj-bw");
    const sumEl = $("#m-summary-line");
    if (!turnEl) return;

    const counts = net.counts || {};
    turnEl.textContent = `${net.turn_relay_pct ?? 0}% relay (${counts.direct || 0}L / ${counts.srflx || 0}S / ${counts.relay || 0}R)`;
    visEl.textContent =
      vis.inference_p50_ms != null ? `${vis.inference_p50_ms} / ${vis.inference_p95_ms} ms` : "--";
    zcEl.textContent = `${proc.zero_copy_pct ?? 0}% (${proc.zero_copy_chunks || 0}/${proc.vault_chunks || 0})`;
    projEl.textContent = `${proj.ten_outlets_30_cams_smart_mbps ?? "--"} / ${proj.fleet_130_outlets_390_cams_smart_mbps ?? "--"} Mbps`;
    const chainLabel = proc.vault_chain_intact === false ? "TAMPERED" : "INTACT";
    const edgeOffload = m.edge && m.edge.broadband_offload_pct != null ? `${m.edge.broadband_offload_pct}%` : "--";
    sumEl.textContent =
      `RSS ${proc.rss_mb ?? 0} MB · Live Bitrate ${net.total_bitrate_kbps ?? 0} kbps · Shards ${fl.shard_count || 1} ` +
      `· Chain ${chainLabel} · Edge Offload ${edgeOffload} · Sub+Boost saves ${proj.bandwidth_savings_pct ?? 0}% vs 24x7 HD`;
  }

  function renderEdgeAndBakeoff(snap) {
    const edge = snap.edge || {};
    const cfg = edge.config || {};
    const outbox = edge.outbox || {};
    const hq = edge.hq_inbox || {};
    const bake = snap.bakeoff || {};
    const unit = bake.unit_economics_inr || {};
    const s10 = bake.scale_10_outlets || {};
    const s130 = bake.scale_130_outlets || {};
    const verdict = bake.verdict || {};

    if ($("#edge-store-id") && document.activeElement !== $("#edge-store-id") && cfg.store_id) {
      $("#edge-store-id").value = cfg.store_id;
    }
    if ($("#edge-capex") && document.activeElement !== $("#edge-capex") && cfg.edge_box_capex_inr != null) {
      $("#edge-capex").value = String(cfg.edge_box_capex_inr);
    }
    if ($("#edge-ret-hours") && document.activeElement !== $("#edge-ret-hours") && cfg.local_retention_hours != null) {
      $("#edge-ret-hours").value = String(cfg.local_retention_hours);
    }
    if ($("#edge-hq-url") && document.activeElement !== $("#edge-hq-url")) {
      $("#edge-hq-url").value = cfg.hq_endpoint_url || "";
    }
    if ($("#edge-lan-only") && document.activeElement !== $("#edge-lan-only")) {
      $("#edge-lan-only").checked = Boolean(cfg.ice_lan_only);
    }
    if ($("#edge-internet-down") && document.activeElement !== $("#edge-internet-down")) {
      $("#edge-internet-down").checked = Boolean(cfg.simulate_internet_down);
    }
    if ($("#edge-outage-wrap")) {
      $("#edge-outage-wrap").classList.toggle("outage-active", Boolean(cfg.simulate_internet_down));
    }

    if ($("#edge-outbox-kpi")) {
      $("#edge-outbox-kpi").textContent = `${outbox.pending_count ?? 0} pending / ${outbox.synced_count ?? 0} synced`;
      $("#edge-hq-kpi").textContent = `${hq.count ?? 0} msgs · ${outbox.broadband_offload_pct ?? 92}% offload`;
      $("#bakeoff-breakeven").textContent =
        unit.capex_breakeven_months != null ? `${unit.capex_breakeven_months} mo` : "--";
      const d130 = s130.tco_delta_36m_inr;
      $("#bakeoff-130-savings").textContent =
        d130 != null ? `${d130 >= 0 ? "Edge saves " : "Cloud saves "}${fmtInr(Math.abs(d130))}` : "--";
    }

    const bakeWrap = $("#bakeoff-table-wrap");
    if (bakeWrap && s10.cloud_only && s130.cloud_only) {
      const renderTier = (label, t) => {
        const c = t.cloud_only;
        const e = t.hybrid_edge_n100;
        const delta = Number(t.tco_delta_36m_inr || 0);
        const deltaText = delta >= 0 ? `Edge cheaper by ${fmtInr(delta)}` : `Cloud cheaper by ${fmtInr(-delta)}`;
        return `
          <tr>
            <td><strong>${escapeHtml(label)} · Pure Cloud Mumbai</strong></td>
            <td class="mono">${escapeHtml(c.store_wan_mbps_per_outlet)} Mbps/store</td>
            <td class="mono">${escapeHtml(c.total_wan_mbps)} Mbps</td>
            <td class="mono">${fmtInr(0)}</td>
            <td class="mono">${fmtInr(c.monthly_opex_inr)}/mo</td>
            <td class="mono">${fmtInr(c.tco_36m_inr)}</td>
            <td><span class="badge badge-warn">Blind During Cut</span></td>
          </tr>
          <tr>
            <td><strong>${escapeHtml(label)} · Store-Edge Intel N100</strong><div style="font-size:0.72rem;color:var(--text-secondary);">${escapeHtml(deltaText)}</div></td>
            <td class="mono">${escapeHtml(e.store_wan_mbps_per_outlet)} Mbps/store</td>
            <td class="mono">${escapeHtml(e.total_wan_mbps)} Mbps (-${escapeHtml(e.wan_upload_saved_pct)}%)</td>
            <td class="mono">${fmtInr(e.capex_one_time_inr)}</td>
            <td class="mono">${fmtInr(e.monthly_opex_inr)}/mo</td>
            <td class="mono">${fmtInr(e.tco_36m_inr)}</td>
            <td><span class="badge badge-ok">7-Day Local Buffer</span></td>
          </tr>
        `;
      };
      bakeWrap.innerHTML = `<div class="table-scroll">
        <table class="data-table">
          <thead>
            <tr>
              <th>Architecture Tier</th>
              <th>Store WAN Upload</th>
              <th>Total WAN Load</th>
              <th>Box CAPEX</th>
              <th>Monthly OPEX</th>
              <th>36-Month TCO</th>
              <th>Outage Resilience</th>
            </tr>
          </thead>
          <tbody>
            ${renderTier("10-Store Pilot (30 Cams)", s10)}
            ${renderTier("130-Store Fleet (390 Cams)", s130)}
          </tbody>
        </table>
      </div>`;
    }

    const vEl = $("#bakeoff-verdict");
    if (vEl && verdict.summary) {
      vEl.className = `verdict-banner${verdict.code === "RECOMMEND_HYBRID_EDGE" ? " recommend" : ""}`;
      vEl.innerHTML = `<strong>${escapeHtml(verdict.code || "BAKEOFF")}:</strong> ${escapeHtml(verdict.summary)}`;
    }

    if ($("#edge-sync-meta")) {
      $("#edge-sync-meta").textContent = cfg.simulate_internet_down
        ? "INTERNET DOWN (SIMULATED)"
        : outbox.last_sync_error
          ? `Err: ${outbox.last_sync_error}`
          : outbox.last_sync_at
            ? `Synced ${fmtDateTime(outbox.last_sync_at)}`
            : "Online · Ready";
    }
    if ($("#hq-inbox-meta")) {
      $("#hq-inbox-meta").textContent = `${hq.count ?? 0} delivered · ${outbox.synced_mb_total ?? 0} MB`;
    }

    const obWrap = $("#edge-outbox-wrap");
    const obItems = outbox.items || [];
    if (obWrap) {
      if (!obItems.length) {
        obWrap.innerHTML = `<div class="empty-state">No queued store events yet. Click Queue Test Event or trigger AI/POS events.</div>`;
      } else {
        obWrap.innerHTML = `<div class="table-scroll"><table class="data-table">
          <thead><tr><th>Status</th><th>Kind / Camera</th><th>Clip / Attempts</th><th>Queued</th></tr></thead>
          <tbody>${obItems.slice(0, 12).map((it) => `<tr>
            <td><span class="badge ${it.status === "SYNCED" ? "badge-ok" : "badge-warn"}">${escapeHtml(it.status)}</span></td>
            <td><strong>${escapeHtml(it.kind)}</strong><div class="mono" style="font-size:0.72rem;color:var(--text-secondary);">${escapeHtml(it.device_id)}</div></td>
            <td class="mono">${escapeHtml(it.clip_filename || "json-only")} · try=${escapeHtml(it.attempts || 0)}</td>
            <td class="mono">${escapeHtml(fmtDateTime(it.created_at))}</td>
          </tr>`).join("")}</tbody>
        </table></div>`;
      }
    }

    const hqWrap = $("#hq-inbox-wrap");
    const hqItems = hq.items || [];
    if (hqWrap) {
      if (!hqItems.length) {
        hqWrap.innerHTML = `<div class="empty-state">HQ inbox is empty. Delivered alerts, POS exceptions, and clip manifests appear here.</div>`;
      } else {
        hqWrap.innerHTML = `<div class="table-scroll"><table class="data-table">
          <thead><tr><th>Item ID</th><th>Store / Kind</th><th>Payload</th><th>Received</th></tr></thead>
          <tbody>${hqItems.slice(0, 12).map((it) => `<tr>
            <td class="mono">${escapeHtml((it.item_id || "").slice(0, 14))}</td>
            <td><strong>${escapeHtml(it.kind)}</strong><div class="mono" style="font-size:0.72rem;color:var(--text-secondary);">${escapeHtml(it.store_id)} · ${escapeHtml(it.device_id)}</div></td>
            <td class="mono">${escapeHtml(JSON.stringify(it.payload || {}).slice(0, 48))}</td>
            <td class="mono">${escapeHtml(fmtDateTime(it.received_at))}</td>
          </tr>`).join("")}</tbody>
        </table></div>`;
      }
    }
  }

  function applySnapshot(snap) {
    state.snapshot = snap;
    renderTopAndAuth(snap);
    renderCameras(snap);
    syncStreams(snap);
    renderDigests(snap);
    renderPos(snap);
    renderShardsAndWebhook(snap);
    renderMetrics(snap);
    renderEdgeAndBakeoff(snap);
    renderVault(snap);
    renderHistory(snap);
    renderDiagnostics(snap);
  }

  // ------------------------------------------------------------------
  // Live SSE + Polling Synchronization
  // ------------------------------------------------------------------
  function connectSse() {
    if (state.sse) {
      state.sse.close();
    }
    const sse = new EventSource("/api/events");
    state.sse = sse;
    sse.onopen = () => {
      $("#badge-sse").className = "badge badge-ok";
      $("#badge-sse").textContent = "SSE: live";
    };
    sse.onerror = () => {
      $("#badge-sse").className = "badge badge-warn";
      $("#badge-sse").textContent = "SSE: reconnecting";
    };
    sse.addEventListener("state", (ev) => {
      try {
        const parsed = JSON.parse(ev.data);
        if (parsed && parsed.data) applySnapshot(parsed.data);
      } catch (_e) {}
    });
    sse.addEventListener("telemetry", (ev) => {
      try {
        const parsed = JSON.parse(ev.data);
        if (!parsed || !parsed.data || !state.snapshot) return;
        state.snapshot.streams = parsed.data.streams || state.snapshot.streams;
        if (parsed.data.recorder) {
          state.snapshot.recorder = {
            policy: parsed.data.recorder.policy || state.snapshot.recorder?.policy,
            active: parsed.data.recorder.active || {},
            vault: parsed.data.recorder.vault || state.snapshot.recorder?.vault,
            chain: parsed.data.recorder.chain || state.snapshot.recorder?.chain,
          };
        }
        if (parsed.data.metrics) state.snapshot.metrics = parsed.data.metrics;
        if (parsed.data.pos) state.snapshot.pos = parsed.data.pos;
        if (parsed.data.edge) state.snapshot.edge = parsed.data.edge;
        if (parsed.data.bakeoff) state.snapshot.bakeoff = parsed.data.bakeoff;
        renderTopAndAuth(state.snapshot);
        syncStreams(state.snapshot);
        if (parsed.data.metrics) renderMetrics(state.snapshot);
        if (parsed.data.pos) renderPos(state.snapshot);
        if (parsed.data.edge || parsed.data.bakeoff) renderEdgeAndBakeoff(state.snapshot);
        if (parsed.data.recorder && (parsed.data.recorder.vault || parsed.data.recorder.chain)) {
          renderVault(state.snapshot);
        }
      } catch (_e) {}
    });
    sse.addEventListener("log", (ev) => {
      try {
        const parsed = JSON.parse(ev.data);
        if (!parsed || !parsed.data || !state.snapshot) return;
        state.snapshot.events = [...(state.snapshot.events || []), parsed.data].slice(-150);
        renderDiagnostics(state.snapshot);
      } catch (_e) {}
    });
  }

  // ------------------------------------------------------------------
  // Event Listeners
  // ------------------------------------------------------------------
  function bindEvents() {
    $("#btn-restore").addEventListener("click", (e) =>
      withButtonBusy(e.currentTarget, "Restoring...", async () => {
        setAlert("");
        try {
          const res = await api("/api/auth/restore", { method: "POST" });
          if (res.state) applySnapshot(res.state);
          showToast("Saved session restored");
        } catch (err) {
          setAlert(err.message);
          showToast(err.message, "err");
        }
      })
    );

    $("#btn-qr").addEventListener("click", (e) =>
      withButtonBusy(e.currentTarget, "Minting...", async () => {
        setAlert("");
        try {
          await api("/api/auth/qr", { method: "POST" });
          const st = await api("/api/state");
          applySnapshot(st);
          showToast("QR challenge ready — scan in ezykam+ app");
        } catch (err) {
          setAlert(err.message);
          showToast(err.message, "err");
        }
      })
    );

    $("#btn-logout").addEventListener("click", async () => {
      try {
        await api("/api/auth/logout", { method: "POST", body: { delete_saved_file: false } });
        applySnapshot(await api("/api/state"));
        showToast("Logged out cleanly");
      } catch (err) {
        showToast(err.message, "err");
      }
    });

    $("#btn-discover").addEventListener("click", (e) =>
      withButtonBusy(e.currentTarget, "Discovering...", async () => {
        setAlert("");
        try {
          const res = await api("/api/discovery", { method: "POST", body: { probe_rtc: true } });
          if (res.state) applySnapshot(res.state);
          showToast("Discovery & RTC capability probe complete");
        } catch (err) {
          setAlert(err.message);
          showToast(err.message, "err");
        }
      })
    );

    $("#btn-probe-all").addEventListener("click", (e) =>
      withButtonBusy(e.currentTarget, "Probing...", async () => {
        try {
          await api("/api/rtc/probe-all", { method: "POST" });
          applySnapshot(await api("/api/state"));
          showToast("Re-probed all cameras");
        } catch (err) {
          showToast(err.message, "err");
        }
      })
    );

    $("#btn-stream-multi").addEventListener("click", (e) =>
      withButtonBusy(e.currentTarget, "Connecting...", async () => {
        setAlert("");
        try {
          const profile = $("#global-profile").value;
          const iceMode = $("#global-ice-mode").value;
          const forceRelay = iceMode === "relay";
          const targetFps = Number($("#global-fps").value || 0);
          const allowHevc = $("#global-hevc").checked;
          await api("/api/cameras/stream-multi", {
            method: "POST",
            body: { profile, force_relay: forceRelay, ice_mode: iceMode, target_fps: targetFps, allow_hevc: allowHevc, max_count: 4 },
          });
          applySnapshot(await api("/api/state"));
          showToast("Multi-stream negotiation complete");
        } catch (err) {
          setAlert(err.message);
          showToast(err.message, "err");
        }
      })
    );

    $("#btn-stop-all").addEventListener("click", async () => {
      const ids = Object.keys((state.snapshot && state.snapshot.streams) || {});
      for (const dev of ids) {
        await api(`/api/cameras/${encodeURIComponent(dev)}/stream/stop`, { method: "POST" });
      }
      applySnapshot(await api("/api/state"));
      showToast("All streams stopped cleanly");
    });

    // Camera inventory delegations
    $("#cameras-container").addEventListener("click", async (ev) => {
      const btn = ev.target.closest("button[data-action]");
      if (!btn) return;
      const act = btn.dataset.action;
      const dev = btn.dataset.dev;
      if (act === "probe-cam") {
        await withButtonBusy(btn, "Probing...", async () => {
          try {
            await api(`/api/cameras/${encodeURIComponent(dev)}/probe`, { method: "POST" });
            applySnapshot(await api("/api/state"));
            showToast(`Probed ${dev}`);
          } catch (err) {
            showToast(err.message, "err");
          }
        });
      } else if (act === "start-cam") {
        const profile = btn.dataset.profile || $("#global-profile").value;
        const iceMode = $("#global-ice-mode").value;
        const forceRelay = iceMode === "relay";
        const targetFps = Number($("#global-fps").value || 0);
        const allowHevc = $("#global-hevc").checked;
        await withButtonBusy(btn, "Starting...", async () => {
          try {
            await api(`/api/cameras/${encodeURIComponent(dev)}/stream/start`, {
              method: "POST",
              body: { profile, force_relay: forceRelay, ice_mode: iceMode, target_fps: targetFps, allow_hevc: allowHevc },
            });
            applySnapshot(await api("/api/state"));
            showToast(`Started ${profile.toUpperCase()} stream`);
          } catch (err) {
            setAlert(err.message);
            showToast(err.message, "err");
          }
        });
      } else if (act === "stop-cam") {
        await api(`/api/cameras/${encodeURIComponent(dev)}/stream/stop`, { method: "POST" });
        applySnapshot(await api("/api/state"));
      } else if (act === "hist-cam") {
        state.selectedHistoryDev = dev;
        $("#history-camera").value = dev;
        $("#btn-query-history").click();
        $("#history-heading").scrollIntoView({ behavior: "smooth" });
      }
    });

    // Live Stream workbench delegations
    const streamsEl = $("#streams-container");
    streamsEl.addEventListener("change", async (ev) => {
      const sel = ev.target.closest('select[data-stream-act="fps-select"]');
      if (!sel) return;
      const dev = sel.dataset.dev;
      try {
        await api(`/api/cameras/${encodeURIComponent(dev)}/fps`, {
          method: "POST",
          body: { target_fps: Number(sel.value) },
        });
        showToast(sel.value === "0" ? "Preview FPS set to Native" : `Preview capped to ${sel.value} fps`);
      } catch (err) {
        showToast(err.message, "err");
      }
    });

    streamsEl.addEventListener("click", async (ev) => {
      const btn = ev.target.closest("button[data-stream-act]");
      if (!btn) return;
      const act = btn.dataset.streamAct;
      const dev = btn.dataset.dev;
      try {
        if (act === "stop") {
          await api(`/api/cameras/${encodeURIComponent(dev)}/stream/stop`, { method: "POST" });
          applySnapshot(await api("/api/state"));
        } else if (act === "snapshot") {
          const res = await api(`/api/cameras/${encodeURIComponent(dev)}/snapshot`, { method: "POST" });
          showToast(`Saved PNG (${res.snapshot.filename})`);
        } else if (act === "clarity-hd" || act === "clarity-sd") {
          const clarity = act === "clarity-hd" ? "main" : "sub";
          await withButtonBusy(btn, "Switching...", async () => {
            await api(`/api/cameras/${encodeURIComponent(dev)}/clarity`, {
              method: "POST",
              body: { clarity },
            });
            applySnapshot(await api("/api/state"));
            showToast(`Switched ${dev} clarity to ${clarity.toUpperCase()}`);
          });
        } else if (act === "boost-hd") {
          await withButtonBusy(btn, "Boosting...", async () => {
            const res = await api(`/api/cameras/${encodeURIComponent(dev)}/boost-hd`, {
              method: "POST",
              body: { duration_s: 30, reason: "manual_operator" },
            });
            applySnapshot(await api("/api/state"));
            const strat = (res.telemetry && res.telemetry.hd_boost && res.telemetry.hd_boost.strategy) || "boosted";
            showToast(`1080p/2K HD Boost active for 30s (${strat})`);
          });
        } else if (act === "speaker-toggle") {
          const next = btn.dataset.speaker !== "1";
          await api(`/api/cameras/${encodeURIComponent(dev)}/speaker`, {
            method: "POST",
            body: { enabled: next },
          });
          btn.dataset.speaker = next ? "1" : "0";
          btn.textContent = `Speaker: ${next ? "On" : "Off"}`;
          showToast(`Speaker ${next ? "enabled" : "muted"}`);
        } else if (act === "vision-overlay") {
          const next = btn.dataset.overlay !== "1";
          btn.dataset.overlay = next ? "1" : "0";
          btn.textContent = `AI Boxes: ${next ? "ON" : "Off"}`;
          const card = btn.closest("[data-stream-card]");
          const img = card && card.querySelector(".video-box img");
          if (img) {
            img.src = next
              ? `/api/cameras/${encodeURIComponent(dev)}/vision/snapshot.jpg?ts=${Date.now()}`
              : `/api/cameras/${encodeURIComponent(dev)}/stream.mjpg?ts=${Date.now()}`;
          }
          showToast(next ? "Switched card to AI bounding-box overlay" : "Switched card back to live MJPEG");
        } else if (act === "after-hours") {
          const next = btn.dataset.afterhours !== "1";
          await api(`/api/cameras/${encodeURIComponent(dev)}/vision/config`, {
            method: "POST",
            body: { after_hours_mode: next },
          });
          applySnapshot(await api("/api/state"));
          showToast(`After-Hours intrusion mode ${next ? "ENABLED" : "disabled"}`);
        } else if (act === "flush-preroll") {
          await withButtonBusy(btn, "Flushing...", async () => {
            const res = await api(`/api/cameras/${encodeURIComponent(dev)}/preroll/flush`, {
              method: "POST",
              body: { trigger: "manual_preroll" },
            });
            applySnapshot(await api("/api/state"));
            const c = res.clip || {};
            showToast(`Saved 30s pre-roll ${c.filename} (${c.zero_copy ? "zero-copy" : "h264"})`);
          });
        } else if (act === "rec-start") {
          await api(`/api/cameras/${encodeURIComponent(dev)}/record/start`, { method: "POST" });
          applySnapshot(await api("/api/state"));
          showToast("Chunk recording started");
        } else if (act === "rec-pause") {
          const paused = btn.dataset.paused !== "0";
          await api(`/api/cameras/${encodeURIComponent(dev)}/record/pause`, {
            method: "POST",
            body: { paused },
          });
          applySnapshot(await api("/api/state"));
        } else if (act === "rec-rotate") {
          await api(`/api/cameras/${encodeURIComponent(dev)}/record/rotate`, { method: "POST" });
          showToast("Chunk rotating & sealing to vault...");
        } else if (act === "rec-stop") {
          const res = await api(`/api/cameras/${encodeURIComponent(dev)}/record/stop`, { method: "POST" });
          applySnapshot(await api("/api/state"));
          showToast(res.completed ? `Saved chunk ${res.completed.filename}` : "Recording stopped");
        }
      } catch (err) {
        showToast(err.message, "err");
      }
    });

    // PTZ press & hold handlers + stop safety
    streamsEl.addEventListener("pointerdown", async (ev) => {
      const btn = ev.target.closest("button[data-ptz]");
      if (!btn) return;
      try {
        await api(`/api/cameras/${encodeURIComponent(btn.dataset.dev)}/ptz/move`, {
          method: "POST",
          body: { direction: btn.dataset.ptz, auto_stop_s: 0.8 },
        });
      } catch (err) {
        showToast(err.message, "err");
      }
    });

    streamsEl.addEventListener("pointerup", async (ev) => {
      const btn = ev.target.closest("button[data-ptz], button[data-ptz-stop]");
      if (!btn) return;
      try {
        await api(`/api/cameras/${encodeURIComponent(btn.dataset.dev)}/ptz/stop`, { method: "POST" });
      } catch (_e) {}
    });

    // Flagship HQ Digest controls
    const runDigest = (kind, btn) =>
      withButtonBusy(btn, "Scanning...", async () => {
        try {
          const sampleIdle = Boolean($("#digest-sample-idle")?.checked);
          await api("/api/digest/generate", {
            method: "POST",
            body: { kind, sample_idle: sampleIdle },
          });
          applySnapshot(await api("/api/state"));
          showToast(`HQ ${kind.toUpperCase()} digest generated`);
        } catch (err) {
          showToast(err.message, "err");
        }
      });
    $("#btn-digest-opening").addEventListener("click", (e) => runDigest("opening", e.currentTarget));
    $("#btn-digest-closing").addEventListener("click", (e) => runDigest("closing", e.currentTarget));
    $("#btn-digest-now").addEventListener("click", (e) => runDigest("ad_hoc", e.currentTarget));
    $("#digest-schedule-form").addEventListener("submit", async (ev) => {
      ev.preventDefault();
      try {
        await api("/api/digest/schedule", {
          method: "POST",
          body: {
            enabled: Boolean($("#digest-sched-enabled").checked),
            opening_hhmm: $("#digest-sched-open").value || "09:00",
            closing_hhmm: $("#digest-sched-close").value || "23:30",
            sample_idle: Boolean($("#digest-sample-idle").checked),
          },
        });
        applySnapshot(await api("/api/state"));
        showToast("Updated daily Opening / Closing digest schedule");
      } catch (err) {
        showToast(err.message, "err");
      }
    });

    // POS Billing Correlation Controls
    $("#pos-order-form").addEventListener("submit", async (ev) => {
      ev.preventDefault();
      const dev = $("#pos-camera").value;
      if (!dev) {
        showToast("Select a camera first", "err");
        return;
      }
      const btn = $("#btn-pos-ingest");
      await withButtonBusy(btn, "Ingesting...", async () => {
        try {
          const off = Number($("#pos-clock-offset").value || 0);
          if (Number.isFinite(off)) {
            await api("/api/pos/settings", { method: "POST", body: { clock_offsets_s: { [dev]: off } } });
          }
          await api("/api/pos/events", {
            method: "POST",
            body: {
              device_id: dev,
              order_id: $("#pos-order-id").value || undefined,
              amount_inr: Number($("#pos-amount").value || 285),
            },
          });
          applySnapshot(await api("/api/state"));
          showToast("POS receipt ingested & correlated");
        } catch (err) {
          showToast(err.message, "err");
        }
      });
    });

    $("#btn-pos-sim-inter").addEventListener("click", (e) =>
      withButtonBusy(e.currentTarget, "Logging...", async () => {
        const dev = $("#pos-camera").value;
        if (!dev) {
          showToast("Select a camera first", "err");
          return;
        }
        try {
          await api("/api/pos/interactions", {
            method: "POST",
            body: { device_id: dev, people_count: 2, counter_staff_count: 1, lights_on: true },
          });
          applySnapshot(await api("/api/state"));
          showToast("Counter handoff interaction logged — awaiting POS receipt or click Reconcile");
        } catch (err) {
          showToast(err.message, "err");
        }
      })
    );

    $("#btn-pos-reconcile").addEventListener("click", (e) =>
      withButtonBusy(e.currentTarget, "Auditing...", async () => {
        try {
          const res = await api("/api/pos/reconcile", {
            method: "POST",
            body: { now_epoch: Date.now() / 1000 + 60 },
          });
          applySnapshot(await api("/api/state"));
          const n = (res.newly_flagged || []).length;
          showToast(n ? `Flagged ${n} UNBILLED exception(s)` : "Audit complete — no aged pending interactions");
        } catch (err) {
          showToast(err.message, "err");
        }
      })
    );

    $("#btn-pos-clear").addEventListener("click", async () => {
      await api("/api/pos/clear", { method: "POST", body: {} });
      applySnapshot(await api("/api/state"));
      showToast("Cleared POS audit ledger");
    });

    $("#pos-table-wrap").addEventListener("click", async (ev) => {
      const btn = ev.target.closest("button[data-pos-sd]");
      if (!btn) return;
      const [dev, st, ed] = btn.dataset.posSd.split("|");
      await withButtonBusy(btn, "Loading...", async () => {
        try {
          await api(`/api/cameras/${encodeURIComponent(dev)}/stream/start`, {
            method: "POST",
            body: { profile: "main", replay: { start_time: Number(st), end_time: Number(ed) } },
          });
          applySnapshot(await api("/api/state"));
          showToast(`Playing SD clip for POS window (${fmtUnixRange(st, ed)})`);
        } catch (err) {
          showToast(err.message, "err");
        }
      });
    });

    // Regional Shards & Webhook Controls
    $("#shard-create-form").addEventListener("submit", async (ev) => {
      ev.preventDefault();
      try {
        const sid = $("#shard-id").value.trim();
        await api("/api/shards", {
          method: "POST",
          body: {
            shard_id: sid,
            label: $("#shard-label").value.trim() || sid,
            region: $("#shard-region").value || "EU",
            start_qr: true,
          },
        });
        $("#shard-id").value = "";
        $("#shard-label").value = "";
        applySnapshot(await api("/api/state"));
        showToast(`Shard '${sid}' created with QR ready to scan`);
      } catch (err) {
        showToast(err.message, "err");
      }
    });

    $("#shards-grid").addEventListener("click", async (ev) => {
      const btn = ev.target.closest("button[data-shard-act]");
      if (!btn) return;
      const act = btn.dataset.shardAct;
      const sid = btn.dataset.shard;
      await withButtonBusy(btn, "...", async () => {
        try {
          if (act === "qr") {
            await api(`/api/shards/${encodeURIComponent(sid)}/qr`, { method: "POST", body: {} });
          } else if (act === "restore") {
            await api(`/api/shards/${encodeURIComponent(sid)}/restore`, { method: "POST", body: {} });
          } else if (act === "delete") {
            await api(`/api/shards/${encodeURIComponent(sid)}`, { method: "DELETE" });
          }
          applySnapshot(await api("/api/state"));
          showToast(`Shard '${sid}' updated (${act})`);
        } catch (err) {
          showToast(err.message, "err");
        }
      });
    });

    $("#btn-check-expiry").addEventListener("click", (e) =>
      withButtonBusy(e.currentTarget, "Checking...", async () => {
        try {
          const res = await api("/api/shards/check-expiry", { method: "POST", body: {} });
          applySnapshot(await api("/api/state"));
          showToast(`Checked shards (${(res.alerts_sent || []).length} webhook alert sent)`);
        } catch (err) {
          showToast(err.message, "err");
        }
      })
    );

    $("#webhook-form").addEventListener("submit", async (ev) => {
      ev.preventDefault();
      try {
        const body = {
          enabled: Boolean($("#wh-enabled").checked),
          webhook_url: $("#wh-url").value.trim(),
        };
        const sec = $("#wh-secret").value.trim();
        if (sec) body.signing_secret = sec;
        await api("/api/notifications/config", { method: "POST", body });
        $("#wh-secret").value = "";
        applySnapshot(await api("/api/state"));
        showToast("Saved webhook configuration");
      } catch (err) {
        showToast(err.message, "err");
      }
    });

    $("#btn-wh-test").addEventListener("click", (e) =>
      withButtonBusy(e.currentTarget, "Sending...", async () => {
        try {
          const res = await api("/api/notifications/test", { method: "POST", body: {} });
          applySnapshot(await api("/api/state"));
          const d = res.delivery || {};
          showToast(d.ok ? `Webhook test HTTP ${d.http_status}` : `Webhook failed: ${d.error}`, d.ok ? "ok" : "err");
        } catch (err) {
          showToast(err.message, "err");
        }
      })
    );

    // Store-Edge config & offline outbox actions
    $("#edge-config-form").addEventListener("submit", async (ev) => {
      ev.preventDefault();
      try {
        await api("/api/edge/config", {
          method: "POST",
          body: {
            store_id: $("#edge-store-id").value,
            edge_box_capex_inr: Number($("#edge-capex").value),
            local_retention_hours: Number($("#edge-ret-hours").value),
            hq_endpoint_url: $("#edge-hq-url").value.trim(),
            ice_lan_only: $("#edge-lan-only").checked,
            simulate_internet_down: $("#edge-internet-down").checked,
          },
        });
        applySnapshot(await api("/api/state"));
        showToast(
          $("#edge-internet-down").checked
            ? "Store Edge saved — SIMULATED OUTAGE ACTIVE (events held locally)"
            : "Updated Store-Edge config & Bake-Off inputs"
        );
      } catch (err) {
        showToast(err.message, "err");
      }
    });

    $("#btn-edge-enqueue-test").addEventListener("click", (e) =>
      withButtonBusy(e.currentTarget, "Queueing...", async () => {
        try {
          const res = await api("/api/edge/outbox/enqueue-test", { method: "POST", body: {} });
          applySnapshot(await api("/api/state"));
          const sync = res.sync || {};
          showToast(
            sync.deferred_offline
              ? `Event held safely in offline FIFO outbox (${sync.pending} pending)`
              : `Event queued & synced to HQ (${sync.synced} synced)`
          );
        } catch (err) {
          showToast(err.message, "err");
        }
      })
    );

    $("#btn-edge-flush").addEventListener("click", (e) =>
      withButtonBusy(e.currentTarget, "Syncing...", async () => {
        try {
          const res = await api("/api/edge/outbox/flush", { method: "POST", body: {} });
          applySnapshot(await api("/api/state"));
          const sync = res.sync || {};
          if (sync.deferred_offline) {
            showToast(sync.error || "Deferred: internet outage simulated", "err");
          } else {
            showToast(`Drained ${sync.synced} outbox item(s) to HQ (${sync.pending} remaining)`);
          }
        } catch (err) {
          showToast(err.message, "err");
        }
      })
    );

    $("#btn-edge-clear").addEventListener("click", async () => {
      await api("/api/edge/clear", { method: "POST", body: {} });
      applySnapshot(await api("/api/state"));
      showToast("Cleared Edge Outbox & HQ Inbox");
    });

    // Vault policy & actions
    $("#policy-form").addEventListener("submit", async (ev) => {
      ev.preventDefault();
      try {
        await api("/api/recorder/policy", {
          method: "POST",
          body: {
            chunk_seconds: Number($("#policy-chunk-seconds").value),
            target_fps: Number($("#policy-fps").value),
            max_total_mb: Number($("#policy-max-mb").value),
            max_age_hours: Number($("#policy-max-hours").value),
            encrypt_at_rest: $("#policy-encrypt").checked,
          },
        });
        applySnapshot(await api("/api/state"));
        showToast("Updated chunked recorder retention policy");
      } catch (err) {
        showToast(err.message, "err");
      }
    });

    $("#btn-verify-chain").addEventListener("click", (e) =>
      withButtonBusy(e.currentTarget, "Verifying...", async () => {
        try {
          const res = await api("/api/vault/verify");
          applySnapshot(await api("/api/state"));
          const audit = res.audit || {};
          showToast(audit.detail || "Chain verified", audit.intact ? "ok" : "err");
        } catch (err) {
          showToast(err.message, "err");
        }
      })
    );

    $("#btn-refresh-vault").addEventListener("click", async () => {
      applySnapshot(await api("/api/state"));
      showToast("Vault refreshed");
    });

    $("#btn-purge-vault").addEventListener("click", async () => {
      if (!window.confirm("Permanently delete ALL sealed MP4 chunks and manifests in the local vault?")) {
        return;
      }
      const res = await api("/api/recordings/purge", { method: "POST", body: {} });
      applySnapshot(await api("/api/state"));
      showToast(`Purged ${res.deleted} chunk(s)`);
    });

    $("#vault-table-wrap").addEventListener("click", async (ev) => {
      const playBtn = ev.target.closest("button[data-vault-play]");
      if (playBtn) {
        $("#modal-title").textContent = playBtn.dataset.vaultTitle || "Chunk Playback";
        $("#modal-subtitle").textContent = playBtn.dataset.vaultPlay;
        $("#modal-download").href = playBtn.dataset.vaultDl || playBtn.dataset.vaultPlay;
        $("#modal-video").src = playBtn.dataset.vaultPlay;
        $("#video-modal").hidden = false;
        return;
      }
      const delBtn = ev.target.closest("button[data-vault-del]");
      if (delBtn) {
        const [dev, d, fn] = delBtn.dataset.vaultDel.split("|");
        await api(`/api/recordings/${encodeURIComponent(dev)}/${encodeURIComponent(d)}/${encodeURIComponent(fn)}`, {
          method: "DELETE",
        });
        applySnapshot(await api("/api/state"));
        showToast(`Deleted ${fn}`);
      }
    });

    // Modal close
    const closeModal = () => {
      const vid = $("#modal-video");
      vid.pause();
      vid.removeAttribute("src");
      vid.load();
      $("#video-modal").hidden = true;
    };
    $("#modal-close").addEventListener("click", closeModal);
    $("#video-modal").addEventListener("click", (ev) => {
      if (ev.target === $("#video-modal")) closeModal();
    });
    document.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape" && !$("#video-modal").hidden) closeModal();
    });

    // Past-Days History Explorer
    const localDateIso = (offsetDays = 0) => {
      const d = new Date(Date.now() + offsetDays * 86400000);
      const y = d.getFullYear();
      const m = String(d.getMonth() + 1).padStart(2, "0");
      const day = String(d.getDate()).padStart(2, "0");
      return `${y}-${m}-${day}`;
    };
    const todayIso = () => localDateIso(0);
    const yesterdayIso = () => localDateIso(-1);
    $("#history-date").value = todayIso();
    $("#btn-date-today").addEventListener("click", () => {
      $("#history-date").value = todayIso();
    });
    $("#btn-date-yesterday").addEventListener("click", () => {
      $("#history-date").value = yesterdayIso();
    });
    $("#history-camera").addEventListener("change", () => {
      state.selectedHistoryDev = $("#history-camera").value;
      if (state.snapshot) renderHistory(state.snapshot);
    });
    $("#btn-query-history").addEventListener("click", (e) =>
      withButtonBusy(e.currentTarget, "Querying...", async () => {
        const dev = $("#history-camera").value;
        if (!dev) {
          showToast("Select a camera first", "err");
          return;
        }
        state.selectedHistoryDev = dev;
        const dateVal = $("#history-date").value || todayIso();
        try {
          await api(`/api/cameras/${encodeURIComponent(dev)}/history`, {
            method: "POST",
            body: { date: dateVal },
          });
          applySnapshot(await api("/api/state"));
          showToast(`Queried archives for ${dateVal}`);
        } catch (err) {
          showToast(err.message, "err");
        }
      })
    );
    $("#history-results").addEventListener("click", async (ev) => {
      const btn = ev.target.closest("button[data-sd-replay]");
      if (!btn) return;
      const [dev, st, ed] = btn.dataset.sdReplay.split("|");
      await withButtonBusy(btn, "Starting...", async () => {
        try {
          await api(`/api/cameras/${encodeURIComponent(dev)}/stream/start`, {
            method: "POST",
            body: { profile: "main", replay: { start_time: Number(st), end_time: Number(ed) } },
          });
          applySnapshot(await api("/api/state"));
          const card = document.querySelector(`[data-stream-card="${CSS.escape(dev)}"]`);
          if (card) card.scrollIntoView({ behavior: "smooth", block: "center" });
          showToast(`Playing SD clip (${fmtUnixRange(st, ed)})`);
        } catch (err) {
          showToast(err.message, "err");
        }
      });
    });

    // Diagnostics tabs
    $$(".tab[data-tab]").forEach((tab) => {
      tab.addEventListener("click", () => {
        $$(".tab[data-tab]").forEach((t) => {
          t.classList.remove("active");
          t.setAttribute("aria-selected", "false");
        });
        $$(".tab-panel").forEach((p) => p.classList.remove("active"));
        tab.classList.add("active");
        tab.setAttribute("aria-selected", "true");
        $(`#tab-${tab.dataset.tab}`).classList.add("active");
      });
    });
  }

  async function init() {
    bindEvents();
    connectSse();
    try {
      const snap = await api("/api/state");
      applySnapshot(snap);
    } catch (err) {
      setAlert(`Failed to initialize state: ${err.message}`);
    }
  }

  init();
})();
