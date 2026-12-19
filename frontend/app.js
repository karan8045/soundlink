(() => {
  "use strict";

  const PROFILES = {
    audible: {
      name: "audible",
      freq0: 850,
      freq1: 2150,
      freqSync: 3700,
      specMin: 400,
      specMax: 4500,
      short0: "850 Hz",
      short1: "2.15 kHz",
      shortSync: "3.7 kHz",
    },
    ultrasonic: {
      name: "ultrasonic",
      freq0: 16000,
      freq1: 18000,
      freqSync: 20000,
      specMin: 15000,
      specMax: 21000,
      short0: "16 kHz",
      short1: "18 kHz",
      shortSync: "20 kHz",
    },
  };

  // App state
  let currentMode = "audible";
  let toneMs = 90;
  let gapMs = 35;
  let isListening = false;
  let lastPacketId = null;
  let txAnimTimer = null;
  let ws = null;
  let reconnectTimer = null;

  // DOM refs
  const statusBadge = document.getElementById("statusBadge");
  const statusText = document.getElementById("statusText");
  const modeAudibleBtn = document.getElementById("modeAudible");
  const modeUltrasonicBtn = document.getElementById("modeUltrasonic");
  const micToggleBtn = document.getElementById("micToggleBtn");
  const micToggleLabel = document.getElementById("micToggleLabel");

  const messageInput = document.getElementById("messageInput");
  const txCharCount = document.getElementById("txCharCount");
  const txDurationEst = document.getElementById("txDurationEst");
  const previewCrcHex = document.getElementById("previewCrcHex");
  const binaryPreview = document.getElementById("binaryPreview");
  const speedBtns = Array.from(document.querySelectorAll(".speed-btn"));
  const transmitBtn = document.getElementById("transmitBtn");
  const transmitBtnLabel = document.getElementById("transmitBtnLabel");
  const loopbackBtn = document.getElementById("loopbackBtn");
  const beaconBtn = document.getElementById("beaconBtn");
  const txProgressBar = document.getElementById("txProgressBar");

  const inputDeviceSelect = document.getElementById("inputDeviceSelect");
  const outputDeviceSelect = document.getElementById("outputDeviceSelect");
  const sensitivitySlider = document.getElementById("sensitivitySlider");
  const sensitivityVal = document.getElementById("sensitivityVal");

  const rxPeakFreq = document.getElementById("rxPeakFreq");
  const rxSnrPill = document.getElementById("rxSnrPill");
  const crcBadge = document.getElementById("crcBadge");
  const diagMicRms = document.getElementById("diagMicRms");
  const diagSyncHits = document.getElementById("diagSyncHits");
  const diagEvent = document.getElementById("diagEvent");
  const det0 = document.getElementById("det0");
  const det1 = document.getElementById("det1");
  const detSync = document.getElementById("detSync");
  const bar0 = document.getElementById("bar0");
  const bar1 = document.getElementById("bar1");
  const barSync = document.getElementById("barSync");
  const freqLabel0 = document.getElementById("freqLabel0");
  const freqLabel1 = document.getElementById("freqLabel1");
  const freqLabelSync = document.getElementById("freqLabelSync");

  const liveBitstream = document.getElementById("liveBitstream");
  const rxBitCount = document.getElementById("rxBitCount");
  const decodedLog = document.getElementById("decodedLog");
  const clearLogBtn = document.getElementById("clearLogBtn");

  const legend0 = document.getElementById("legend0");
  const legend1 = document.getElementById("legend1");
  const legendSync = document.getElementById("legendSync");
  const bandRangePill = document.getElementById("bandRangePill");
  const freqLabelsOverlay = document.getElementById("freqLabelsOverlay");
  const signalLevelFill = document.getElementById("signalLevelFill");
  const signalLevelPct = document.getElementById("signalLevelPct");
  const wsStatusDot = document.getElementById("wsStatusDot");
  const wsStatusText = document.getElementById("wsStatusText");
  const toastEl = document.getElementById("toast");

  const waterfallCanvas = document.getElementById("waterfallCanvas");
  const wfCtx = waterfallCanvas.getContext("2d", { alpha: false });
  const meterCanvas = document.getElementById("meterCanvas");
  const meterCtx = meterCanvas.getContext("2d", { alpha: false });

  // Offscreen color LUT for spectrogram (256 entries: deep obsidian -> teal -> cyan -> amber -> hot white)
  const COLOR_LUT = new Uint8ClampedArray(256 * 3);
  (function buildColorLUT() {
    const stops = [
      { t: 0.0, r: 3, g: 6, b: 12 },
      { t: 0.22, r: 6, g: 24, b: 44 },
      { t: 0.44, r: 6, g: 118, b: 148 },
      { t: 0.64, r: 34, g: 211, b: 238 },
      { t: 0.82, r: 245, g: 158, b: 11 },
      { t: 0.94, r: 254, g: 240, b: 138 },
      { t: 1.0, r: 255, g: 255, b: 255 },
    ];
    for (let i = 0; i < 256; i++) {
      const x = i / 255;
      let a = stops[0];
      let b = stops[stops.length - 1];
      for (let s = 0; s < stops.length - 1; s++) {
        if (x >= stops[s].t && x <= stops[s + 1].t) {
          a = stops[s];
          b = stops[s + 1];
          break;
        }
      }
      const f = b.t === a.t ? 0 : (x - a.t) / (b.t - a.t);
      COLOR_LUT[i * 3] = Math.round(a.r + (b.r - a.r) * f);
      COLOR_LUT[i * 3 + 1] = Math.round(a.g + (b.g - a.g) * f);
      COLOR_LUT[i * 3 + 2] = Math.round(a.b + (b.b - a.b) * f);
    }
  })();

  let toastTimer = null;
  function showToast(msg, isError = false) {
    toastEl.textContent = msg;
    toastEl.classList.toggle("error", isError);
    toastEl.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toastEl.classList.remove("show"), 3200);
  }

  // Exact CRC-8 matching backend/modem.py (poly 0x07, init 0x00)
  function crc8(bytes) {
    let crc = 0;
    for (let i = 0; i < bytes.length; i++) {
      crc ^= bytes[i];
      for (let b = 0; b < 8; b++) {
        crc = crc & 0x80 ? ((crc << 1) ^ 0x07) & 0xff : (crc << 1) & 0xff;
      }
    }
    return crc;
  }

  function escapeHtml(str) {
    return str
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");
  }

  function updateBinaryPreview() {
    const text = messageInput.value;
    const encoder = new TextEncoder();
    const bytes = encoder.encode(text);
    txCharCount.textContent = `${bytes.length} B`;

    if (bytes.length === 0) {
      previewCrcHex.textContent = "—";
      txDurationEst.textContent = "0.0s";
      binaryPreview.innerHTML = `<span class="bit-placeholder">Enter a message to preview its binary frame</span>`;
      return;
    }

    const crc = crc8(bytes);
    const crcHex = `0x${crc.toString(16).toUpperCase().padStart(2, "0")}`;
    const crcBits = crc.toString(2).padStart(8, "0");
    previewCrcHex.textContent = crcHex;

    const totalBits = (bytes.length + 1) * 8;
    const durMs = 120 + toneMs * 2 + gapMs + totalBits * (toneMs + gapMs) + toneMs * 2 + 160;
    txDurationEst.textContent = `~${(durMs / 1000).toFixed(1)}s`;

    const colorizeBits = (bits) =>
      bits
        .split("")
        .map((ch) => `<span class="bit-${ch}">${ch}</span>`)
        .join("");

    let html = `<span class="frame-pill pill-sync">SYNC</span>`;
    for (let i = 0; i < bytes.length; i++) {
      const b = bytes[i].toString(2).padStart(8, "0");
      html += `<span class="byte-group" title="Byte ${i + 1}: 0x${bytes[i].toString(16).toUpperCase().padStart(2, "0")}">${colorizeBits(b)}</span>`;
    }
    html += `<span class="frame-pill pill-crc" title="CRC-8 ${crcHex}">${crcBits}</span>`;
    html += `<span class="frame-pill pill-sync">SYNC</span>`;
    binaryPreview.innerHTML = html;
  }

  function updateModeLabels(mode) {
    currentMode = mode;
    const p = PROFILES[mode] || PROFILES.audible;
    modeAudibleBtn.classList.toggle("active", mode === "audible");
    modeUltrasonicBtn.classList.toggle("active", mode === "ultrasonic");

    freqLabel0.textContent = `${p.freq0} Hz`;
    freqLabel1.textContent = `${p.freq1} Hz`;
    freqLabelSync.textContent = `${p.freqSync} Hz`;

    legend0.textContent = `0 · ${p.short0}`;
    legend1.textContent = `1 · ${p.short1}`;
    legendSync.textContent = `SYNC · ${p.shortSync}`;
    bandRangePill.textContent = `${p.specMin}–${p.specMax} Hz`;

    renderFrequencyOverlay(p);
  }

  function freqToPctFromTop(freq, p) {
    const ratio = (freq - p.specMin) / (p.specMax - p.specMin);
    return (1 - ratio) * 100;
  }

  function renderFrequencyOverlay(p) {
    const lines = [
      { freq: p.freqSync, label: `${p.freqSync} Hz · SYNC`, cls: "sym-sync" },
      { freq: p.freq1, label: `${p.freq1} Hz · BIT 1`, cls: "sym-1" },
      { freq: p.freq0, label: `${p.freq0} Hz · BIT 0`, cls: "sym-0" },
    ];
    let html = "";
    for (const item of lines) {
      const top = freqToPctFromTop(item.freq, p).toFixed(2);
      html += `<div class="freq-guide-line ${item.cls}" style="top:${top}%"></div>`;
      html += `<span class="freq-guide-tag ${item.cls}" style="top:${top}%">${item.label}</span>`;
    }
    html += `<span class="freq-guide-tag edge" style="top:6%">${p.specMax} Hz</span>`;
    html += `<span class="freq-guide-tag edge" style="top:94%">${p.specMin} Hz</span>`;
    freqLabelsOverlay.innerHTML = html;
  }

  function setStatusBadge(state) {
    statusBadge.className = "status-badge";
    switch (state) {
      case "LISTENING":
        statusBadge.classList.add("status-listening");
        statusText.textContent = "Listening";
        break;
      case "RECEIVING":
        statusBadge.classList.add("status-receiving");
        statusText.textContent = "Receiving";
        break;
      case "MESSAGE_OK":
        statusBadge.classList.add("status-ok");
        statusText.textContent = "CRC Verified";
        break;
      case "CRC_ERROR":
        statusBadge.classList.add("status-error");
        statusText.textContent = "CRC Error";
        break;
      default:
        statusBadge.classList.add("status-idle");
        statusText.textContent = "Idle";
        break;
    }
  }

  function updateMicButton(listening) {
    isListening = listening;
    micToggleBtn.classList.toggle("active", listening);
    micToggleLabel.textContent = listening ? "Stop Mic" : "Start Mic";
  }

  function appendLogEntry(t) {
    const empty = decodedLog.querySelector(".log-empty");
    if (empty) empty.remove();

    const ts = new Date().toLocaleTimeString([], { hour12: false });
    const entry = document.createElement("div");
    entry.className = `log-entry ${t.crc_valid ? "" : "err"}`;
    const srcCls = t.source === "loopback" ? "src-loopback" : "src-mic";
    const srcLabel = t.source === "loopback" ? "LOOPBACK" : "MIC";
    const crcLabel = t.crc_valid
      ? `CRC OK (${t.crc_expected || "—"})`
      : `CRC FAIL (${t.crc_received || "—"} ≠ ${t.crc_expected || "—"})`;

    entry.innerHTML = `
      <div class="log-entry-top">
        <span>${ts} <span class="log-source ${srcCls}">${srcLabel}</span></span>
        <span class="log-crc ${t.crc_valid ? "ok" : "bad"}">${crcLabel}</span>
      </div>
      <div class="log-msg">${escapeHtml(t.decoded_message || "(empty / undecodable)")}</div>
    `;
    decodedLog.prepend(entry);

    // Keep log tidy
    while (decodedLog.children.length > 25) {
      decodedLog.removeChild(decodedLog.lastElementChild);
    }
  }

  function renderBitstream(bits) {
    if (!bits) {
      rxBitCount.textContent = "0 bits";
      liveBitstream.innerHTML = `<span class="bit-placeholder">Awaiting SYNC marker…</span>`;
      return;
    }
    rxBitCount.textContent = `${bits.length} bits`;
    let html = "";
    for (let i = 0; i < bits.length; i++) {
      const ch = bits[i];
      html += `<span class="stream-bit b${ch}">${ch}</span>`;
      if ((i + 1) % 8 === 0 && i < bits.length - 1) {
        html += `<span class="stream-gap"></span>`;
      }
    }
    liveBitstream.innerHTML = html;
    liveBitstream.scrollLeft = liveBitstream.scrollWidth;
  }

  // Canvas Sizing (HiDPI / Retina crisp)
  let wfWidth = 800;
  let wfHeight = 250;
  let meterWidth = 140;
  let meterHeight = 250;

  function resizeCanvases() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);

    const wfRect = waterfallCanvas.parentElement.getBoundingClientRect();
    wfWidth = Math.max(200, Math.floor(wfRect.width));
    wfHeight = Math.max(120, Math.floor(wfRect.height));
    waterfallCanvas.width = Math.floor(wfWidth * dpr);
    waterfallCanvas.height = Math.floor(wfHeight * dpr);
    wfCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
    wfCtx.fillStyle = "#03060a";
    wfCtx.fillRect(0, 0, wfWidth, wfHeight);

    const mRect = meterCanvas.parentElement.getBoundingClientRect();
    meterWidth = Math.max(60, Math.floor(mRect.width));
    meterHeight = Math.max(120, Math.floor(mRect.height));
    meterCanvas.width = Math.floor(meterWidth * dpr);
    meterCanvas.height = Math.floor(meterHeight * dpr);
    meterCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
    meterCtx.fillStyle = "#03060a";
    meterCtx.fillRect(0, 0, meterWidth, meterHeight);
  }

  window.addEventListener("resize", resizeCanvases);

  const COL_WIDTH = 4; // pixels scrolled per telemetry frame (~100 px/sec at 25 Hz)

  function drawWaterfallAndMeter(spectrum, profile) {
    if (!Array.isArray(spectrum) || spectrum.length === 0) return;

    // Shift existing spectrogram left cleanly (device-pixel safe via canvas blit)
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const shiftPx = COL_WIDTH;
    wfCtx.save();
    wfCtx.setTransform(1, 0, 0, 1, 0, 0);
    const srcW = waterfallCanvas.width;
    const srcH = waterfallCanvas.height;
    const dShift = Math.round(shiftPx * dpr);
    wfCtx.drawImage(waterfallCanvas, dShift, 0, srcW - dShift, srcH, 0, 0, srcW - dShift, srcH);
    wfCtx.restore();

    // Paint newest FFT column on the right edge (low freq bottom, high freq top)
    const nBins = spectrum.length;
    const x = wfWidth - shiftPx;
    const bandH = wfHeight / nBins;
    for (let i = 0; i < nBins; i++) {
      const val = Math.max(0, Math.min(1, spectrum[i]));
      const lutIdx = Math.min(255, Math.floor(val * 255)) * 3;
      const r = COLOR_LUT[lutIdx];
      const g = COLOR_LUT[lutIdx + 1];
      const b = COLOR_LUT[lutIdx + 2];
      const y = wfHeight - (i + 1) * bandH;
      wfCtx.fillStyle = `rgb(${r},${g},${b})`;
      wfCtx.fillRect(x, y, shiftPx + 0.5, bandH + 0.8);
    }

    // Draw live vertical FFT Frequency Meter bar on right panel
    meterCtx.fillStyle = "#03060a";
    meterCtx.fillRect(0, 0, meterWidth, meterHeight);

    // Subtle horizontal ticks matching symbol frequencies
    const symGuides = [
      { freq: profile.freq0, color: "rgba(34, 211, 238, 0.25)" },
      { freq: profile.freq1, color: "rgba(245, 158, 11, 0.25)" },
      { freq: profile.freqSync, color: "rgba(16, 185, 129, 0.25)" },
    ];
    for (const g of symGuides) {
      const gy = (1 - (g.freq - profile.specMin) / (profile.specMax - profile.specMin)) * meterHeight;
      meterCtx.strokeStyle = g.color;
      meterCtx.lineWidth = 1;
      meterCtx.beginPath();
      meterCtx.moveTo(0, gy);
      meterCtx.lineTo(meterWidth, gy);
      meterCtx.stroke();
    }

    // Filled gradient spectrum bars
    const grad = meterCtx.createLinearGradient(0, 0, meterWidth, 0);
    grad.addColorStop(0, "rgba(34, 211, 238, 0.55)");
    grad.addColorStop(0.6, "rgba(34, 211, 238, 0.95)");
    grad.addColorStop(0.88, "rgba(245, 158, 11, 0.95)");
    grad.addColorStop(1, "rgba(255, 255, 255, 1)");
    meterCtx.fillStyle = grad;

    for (let i = 0; i < nBins; i++) {
      const val = Math.max(0, Math.min(1, spectrum[i]));
      const y = meterHeight - (i + 1) * (meterHeight / nBins);
      const w = val * (meterWidth - 6);
      if (w > 1) {
        meterCtx.fillRect(0, y, w, Math.max(1.2, meterHeight / nBins - 0.3));
      }
    }
  }

  function handleTelemetry(t) {
    if (t.mode && t.mode !== currentMode) {
      updateModeLabels(t.mode);
    }
    const profile = PROFILES[currentMode] || PROFILES.audible;

    if (typeof t.listening === "boolean" && t.listening !== isListening) {
      updateMicButton(t.listening);
    }

    setStatusBadge(t.state);

    // Peak freq, SNR & signal meter
    rxPeakFreq.textContent = t.peak_freq ? `${Math.round(t.peak_freq)} Hz` : "0 Hz";
    if (rxSnrPill) {
      const snr = typeof t.snr_db === "number" ? t.snr_db : 0;
      rxSnrPill.textContent = `${snr > 0 ? "+" : ""}${snr.toFixed(1)} dB`;
    }
    const lvl = Math.max(0, Math.min(1, t.signal_level || 0));
    const pct = Math.round(lvl * 100);
    signalLevelFill.style.width = `${pct}%`;
    signalLevelPct.textContent = `${pct}%`;

    // Glowing symbol detector pods driven by local SNR (looks balanced at both 850 Hz and 5.55 kHz!)
    const det = t.detected_symbol;
    det0.classList.toggle("lit-0", det === "0");
    det1.classList.toggle("lit-1", det === "1");
    detSync.classList.toggle("lit-sync", det === "SYNC");

    const snrs = t.symbol_snrs || {};
    const snrToPct = (v) => {
      if (!v || v <= 1.2) return 0;
      return Math.min(100, Math.round(((Math.log10(v) * 20) / 34) * 100));
    };
    bar0.style.width = `${snrToPct(snrs["0"])}%`;
    bar1.style.width = `${snrToPct(snrs["1"])}%`;
    barSync.style.width = `${snrToPct(snrs["SYNC"])}%`;

    // Live RX diagnostics strip
    if (diagMicRms && diagSyncHits && diagEvent) {
      if (!t.listening && t.source !== "loopback") {
        diagMicRms.textContent = "OFF";
        diagMicRms.className = "";
      } else {
        const rms = typeof t.input_rms === "number" ? t.input_rms : 0;
        if (rms < 0.0002) {
          diagMicRms.textContent = "SILENT";
          diagMicRms.className = "silent";
        } else {
          diagMicRms.textContent = rms.toFixed(3);
          diagMicRms.className = "live";
        }
      }
      diagSyncHits.textContent = String(t.sync_hits || 0);
      diagEvent.textContent = t.last_event || (t.listening ? "Awaiting SYNC marker…" : "Click Start Mic to listen");
    }

    // Bitstream
    renderBitstream(t.live_bits || "");

    // CRC badge + log entry on new packet_id
    if (t.packet_id && t.packet_id !== lastPacketId && t.decoded_message !== null && t.decoded_message !== undefined) {
      lastPacketId = t.packet_id;
      crcBadge.className = `crc-badge ${t.crc_valid ? "crc-valid" : "crc-invalid"}`;
      crcBadge.textContent = t.crc_valid ? `CRC OK · ${t.crc_expected || ""}` : "CRC ERROR";
      appendLogEntry(t);
    } else if (t.state === "MESSAGE_OK" && t.crc_valid === true) {
      crcBadge.className = "crc-badge crc-valid";
      crcBadge.textContent = `CRC OK · ${t.crc_expected || ""}`;
    } else if (t.state === "CRC_ERROR") {
      crcBadge.className = "crc-badge crc-invalid";
      crcBadge.textContent = "CRC ERROR";
    }

    // Waterfall + FFT meter
    drawWaterfallAndMeter(t.spectrum, profile);
  }

  function connectWebSocket() {
    if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) {
      return;
    }
    const proto = window.location.protocol === "https:" ? "wss" : "ws";
    const url = `${proto}://${window.location.host}/ws/telemetry`;
    ws = new WebSocket(url);

    ws.onopen = () => {
      wsStatusDot.className = "ws-dot online";
      wsStatusText.textContent = "Telemetry Live · 25 Hz";
    };

    ws.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data);
        handleTelemetry(data);
      } catch (_) {
        // Ignore malformed frame
      }
    };

    ws.onclose = () => {
      wsStatusDot.className = "ws-dot offline";
      wsStatusText.textContent = "Reconnecting…";
      clearTimeout(reconnectTimer);
      reconnectTimer = setTimeout(connectWebSocket, 1200);
    };

    ws.onerror = () => {
      ws.close();
    };
  }

  async function apiPost(path, body = {}) {
    const res = await fetch(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.detail || `Request failed (${res.status})`);
    }
    return data;
  }

  async function loadDevices() {
    try {
      const res = await fetch("/api/devices");
      const data = await res.json();
      inputDeviceSelect.innerHTML = `<option value="">System Default</option>`;
      outputDeviceSelect.innerHTML = `<option value="">System Default</option>`;
      if (!data.available) {
        showToast(data.error || "Audio devices unavailable", true);
        return;
      }
      for (const dev of data.inputs || []) {
        const opt = document.createElement("option");
        opt.value = dev.index;
        opt.textContent = dev.is_default_input ? `★ ${dev.name}` : dev.name;
        inputDeviceSelect.appendChild(opt);
      }
      for (const dev of data.outputs || []) {
        const opt = document.createElement("option");
        opt.value = dev.index;
        opt.textContent = dev.is_default_output ? `★ ${dev.name}` : dev.name;
        outputDeviceSelect.appendChild(opt);
      }
    } catch (err) {
      console.warn("Device enumeration failed:", err);
    }
  }

  function startTxProgress(durationS) {
    clearInterval(txAnimTimer);
    const start = performance.now();
    const totalMs = Math.max(200, durationS * 1000);
    transmitBtn.disabled = true;
    transmitBtnLabel.textContent = "Transmitting…";
    txProgressBar.style.width = "2%";

    txAnimTimer = setInterval(() => {
      const pct = Math.min(100, ((performance.now() - start) / totalMs) * 100);
      txProgressBar.style.width = `${pct.toFixed(1)}%`;
      if (pct >= 100) {
        clearInterval(txAnimTimer);
        setTimeout(() => {
          txProgressBar.style.width = "0%";
          transmitBtn.disabled = false;
          transmitBtnLabel.textContent = "Transmit via Sound";
        }, 180);
      }
    }, 50);
  }

  // Event Listeners
  messageInput.addEventListener("input", updateBinaryPreview);

  speedBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      speedBtns.forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      toneMs = parseInt(btn.dataset.tone, 10);
      gapMs = parseInt(btn.dataset.gap, 10);
      updateBinaryPreview();
    });
  });

  [modeAudibleBtn, modeUltrasonicBtn].forEach((btn) => {
    btn.addEventListener("click", async () => {
      const targetMode = btn.dataset.mode;
      try {
        await apiPost("/api/mode", { mode: targetMode });
        updateModeLabels(targetMode);
        showToast(`Switched to ${targetMode === "audible" ? "Audible 0.85/2.15/3.7 kHz" : "Ultrasonic 16/18/20 kHz"}`);
      } catch (err) {
        showToast(err.message, true);
      }
    });
  });

  micToggleBtn.addEventListener("click", async () => {
    try {
      if (isListening) {
        await apiPost("/api/listener/stop");
        updateMicButton(false);
        showToast("Microphone listener stopped");
      } else {
        const device = inputDeviceSelect.value === "" ? null : parseInt(inputDeviceSelect.value, 10);
        await apiPost("/api/listener/start", { device, mode: currentMode });
        updateMicButton(true);
        showToast("Listening for AFSK frames…");
      }
    } catch (err) {
      showToast(err.message, true);
    }
  });

  transmitBtn.addEventListener("click", async () => {
    const message = messageInput.value;
    if (!message || message.trim().length === 0) {
      showToast("Enter a message before transmitting.", true);
      return;
    }
    const outputDevice = outputDeviceSelect.value === "" ? null : parseInt(outputDeviceSelect.value, 10);
    try {
      const res = await apiPost("/api/send", {
        message,
        mode: currentMode,
        tone_ms: toneMs,
        gap_ms: gapMs,
        output_device: outputDevice,
      });
      startTxProgress(res.duration_s);
      showToast(`TX started · ${res.byte_count} bytes · CRC ${res.crc_hex} (${res.duration_s}s)`);
    } catch (err) {
      showToast(err.message, true);
    }
  });

  loopbackBtn.addEventListener("click", async () => {
    const message = messageInput.value;
    if (!message || message.trim().length === 0) {
      showToast("Enter a message to test loopback.", true);
      return;
    }
    loopbackBtn.disabled = true;
    try {
      const res = await apiPost("/api/loopback", {
        message,
        mode: currentMode,
        tone_ms: toneMs,
        gap_ms: gapMs,
        replay_waterfall: true,
      });
      if (res.ok) {
        showToast(`Loopback PASS ✓ "${res.decoded_message}" · CRC ${res.crc_hex}`);
      } else {
        showToast(`Loopback FAIL: ${res.error || "CRC mismatch"}`, true);
      }
    } catch (err) {
      showToast(err.message, true);
    } finally {
      loopbackBtn.disabled = false;
    }
  });

  if (beaconBtn) {
    beaconBtn.addEventListener("click", async () => {
      const outputDevice = outputDeviceSelect.value === "" ? null : parseInt(outputDeviceSelect.value, 10);
      beaconBtn.disabled = true;
      try {
        const res = await apiPost("/api/test-tone", {
          mode: currentMode,
          output_device: outputDevice,
        });
        showToast(`Beacon playing: SYNC → 0 → 1 → SYNC (${res.duration_s}s)`);
        setTimeout(() => { beaconBtn.disabled = false; }, Math.max(400, res.duration_s * 1000));
      } catch (err) {
        beaconBtn.disabled = false;
        showToast(err.message, true);
      }
    });
  }

  sensitivitySlider.addEventListener("input", () => {
    sensitivityVal.textContent = `${parseFloat(sensitivitySlider.value).toFixed(1)}×`;
  });
  sensitivitySlider.addEventListener("change", async () => {
    try {
      await apiPost("/api/sensitivity", { threshold_scale: parseFloat(sensitivitySlider.value) });
    } catch (err) {
      showToast(err.message, true);
    }
  });

  clearLogBtn.addEventListener("click", () => {
    decodedLog.innerHTML = `<div class="log-empty">Log cleared. Start the microphone or click <strong>Loopback</strong>.</div>`;
    crcBadge.className = "crc-badge crc-idle";
    crcBadge.textContent = "CRC STANDBY";
  });

  // Boot sequence
  updateModeLabels("audible");
  updateBinaryPreview();
  resizeCanvases();
  loadDevices();
  connectWebSocket();
})();
