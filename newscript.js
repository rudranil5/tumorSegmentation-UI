/* ==========================================================================
   OncoFusion — Frontend Diagnostic Controller (newscript.js)
   100% Aligned with main_3.py (/api/v1/status & /api/v1/segment)
   ========================================================================== */

(() => {
  'use strict';

  // --------------------------------------------------------------------------
  // 1. CONFIGURATION & GLOBAL STATE
  // --------------------------------------------------------------------------
  const API_BASE =
    window.location.port === '8000'
      ? window.location.origin
      : 'http://127.0.0.1:8000';

  const STORAGE_KEY_SCANS = 'oncofusion_scans_v3';
  const STORAGE_KEY_ACTIVE = 'oncofusion_active_idx_v3';

  const state = {
    backendOnline: false,
    segModelsReady: {},
    scans: [],
    activeIndex: 0,
    activeModel: 'normal', // 'normal' | 'seg' | 'patch'
    maskInvert: false,
    showBBoxOverlay: false,
    stagedBrain: {
      flair: null,
      t1ce: null,
      t2: null,
    },
    pendingSlotTarget: null,
  };

  // --------------------------------------------------------------------------
  // 2. UI ANIMATIONS & NAVIGATION POLISH
  // --------------------------------------------------------------------------
  function initButtonRipples() {
    document.addEventListener('click', (e) => {
      const target = e.target.closest(
        '.btn-primary, .btn-secondary-outline, .model-switch-btn, .pill-btn, .nav-item'
      );
      if (!target) return;

      const rect = target.getBoundingClientRect();
      const size = Math.max(rect.width, rect.height);
      const ripple = document.createElement('span');
      ripple.className = 'btn-ripple';
      ripple.style.width = `${size}px`;
      ripple.style.height = `${size}px`;
      ripple.style.left = `${e.clientX - rect.left - size / 2}px`;
      ripple.style.top = `${e.clientY - rect.top - size / 2}px`;
      target.appendChild(ripple);
      setTimeout(() => ripple.remove(), 600);
    });
  }

  function initSmoothPageTransitions() {
    document.addEventListener('click', (e) => {
      const link = e.target.closest('a[href]');
      if (!link) return;
      const href = link.getAttribute('href');
      if (
        !href ||
        href.startsWith('#') ||
        href.startsWith('mailto:') ||
        href.startsWith('http') ||
        link.target === '_blank'
      ) {
        return;
      }
      e.preventDefault();
      document.body.classList.add('page-exiting');
      setTimeout(() => {
        window.location.href = href;
      }, 150);
    });
  }

  function triggerDiagnosticFlicker(el) {
    if (!el) return;
    el.classList.remove('diagnostic-flicker');
    void el.offsetWidth;
    el.classList.add('diagnostic-flicker');
  }

  // --------------------------------------------------------------------------
  // 3. SESSION STORAGE PERSISTENCE
  // --------------------------------------------------------------------------
  function saveSessionState() {
    try {
      sessionStorage.setItem(STORAGE_KEY_SCANS, JSON.stringify(state.scans));
      sessionStorage.setItem(STORAGE_KEY_ACTIVE, String(state.activeIndex));
    } catch (_) {
      if (state.scans.length > 1) {
        state.scans = state.scans.slice(-2);
        state.activeIndex = state.scans.length - 1;
        try {
          sessionStorage.setItem(STORAGE_KEY_SCANS, JSON.stringify(state.scans));
          sessionStorage.setItem(STORAGE_KEY_ACTIVE, String(state.activeIndex));
        } catch (__) {
          // Ignore if storage quota is exceeded
        }
      }
    }
  }

  function loadSessionState() {
    try {
      const raw = sessionStorage.getItem(STORAGE_KEY_SCANS);
      const idx = parseInt(sessionStorage.getItem(STORAGE_KEY_ACTIVE) || '0', 10);
      if (raw) {
        const parsed = JSON.parse(raw);
        if (Array.isArray(parsed)) {
          state.scans = parsed;
          state.activeIndex = Math.max(0, Math.min(idx, parsed.length - 1));
        }
      }
    } catch (_) {
      state.scans = [];
      state.activeIndex = 0;
    }
  }

  // --------------------------------------------------------------------------
  // 4. BACKEND API CLIENT (/api/v1/status & /api/v1/segment)
  // --------------------------------------------------------------------------
  async function checkBackendStatus() {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 3500);
    try {
      const res = await fetch(`${API_BASE}/api/v1/status`, {
        signal: controller.signal,
      });
      clearTimeout(timer);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();

      // main_3.py returns { device, checkpoints, segmentation_models_ready, inference_ready }
      state.backendOnline = Boolean(
        data && (typeof data.inference_ready === 'boolean' || data.device)
      );
      state.segModelsReady = (data && data.segmentation_models_ready) || {};
    } catch (_) {
      clearTimeout(timer);
      state.backendOnline = false;
      state.segModelsReady = {};
    }
    updateBackendStatusUI();
    return state.backendOnline;
  }

  function updateBackendStatusUI() {
    const dot = document.getElementById('backend-conn-dot');
    const text = document.getElementById('backend-conn-text');
    const offlineBanner = document.getElementById('offline-backend-banner');

    if (dot && text) {
      dot.className = `dot ${state.backendOnline ? 'emerald' : 'rose'}`;
      text.textContent = state.backendOnline
        ? 'FastAPI Backend Online'
        : 'Offline Mode (UI Preview)';
    }

    if (offlineBanner) {
      offlineBanner.classList.toggle('hidden-stage', state.backendOnline);
    }
  }

  async function callSegmentBackend(formData) {
    try {
      const res = await fetch(`${API_BASE}/api/v1/segment?include_pdc=true`, {
        method: 'POST',
        body: formData,
      });
      if (!res.ok) {
        const errDetail = await res.text();
        console.warn('Backend /api/v1/segment error:', res.status, errDetail);
        return { _error: errDetail };
      }
      const data = await res.json();
      state.backendOnline = true;
      updateBackendStatusUI();
      return data;
    } catch (err) {
      console.warn('Backend unreachable, using client-side fallback:', err);
      state.backendOnline = false;
      updateBackendStatusUI();
      return null;
    }
  }

  // --------------------------------------------------------------------------
  // 5. MEDICAL IMAGE PARSERS (NIfTI-1, DICOM, OTSU, PDC GRID & MORPHOMETRY)
  // --------------------------------------------------------------------------
  function normalizeFloatArrayTo256DataUrl(floatArr, srcW, srcH, rotate90CCW = false) {
    let minVal = Infinity;
    let maxVal = -Infinity;
    for (let i = 0; i < floatArr.length; i++) {
      const v = floatArr[i];
      if (Number.isFinite(v)) {
        if (v < minVal) minVal = v;
        if (v > maxVal) maxVal = v;
      }
    }
    if (!Number.isFinite(minVal) || maxVal <= minVal) {
      minVal = 0;
      maxVal = 1;
    }

    const tempCanvas = document.createElement('canvas');
    tempCanvas.width = rotate90CCW ? srcH : srcW;
    tempCanvas.height = rotate90CCW ? srcW : srcH;
    const tCtx = tempCanvas.getContext('2d');
    const imgData = tCtx.createImageData(tempCanvas.width, tempCanvas.height);
    const out = imgData.data;
    const range = maxVal - minVal;

    for (let y = 0; y < srcH; y++) {
      for (let x = 0; x < srcW; x++) {
        const raw = floatArr[y * srcW + x];
        const norm = Math.max(0, Math.min(255, Math.round(((raw - minVal) / range) * 255)));
        const dx = rotate90CCW ? y : x;
        const dy = rotate90CCW ? srcW - 1 - x : y;
        const idx = (dy * tempCanvas.width + dx) * 4;
        out[idx] = norm;
        out[idx + 1] = norm;
        out[idx + 2] = norm;
        out[idx + 3] = 255;
      }
    }
    tCtx.putImageData(imgData, 0, 0);

    const outCanvas = document.createElement('canvas');
    outCanvas.width = 256;
    outCanvas.height = 256;
    const oCtx = outCanvas.getContext('2d');
    oCtx.imageSmoothingEnabled = true;
    oCtx.drawImage(tempCanvas, 0, 0, 256, 256);
    return outCanvas.toDataURL('image/png');
  }

  async function decompressGzipIfNeeded(arrayBuffer, fileName) {
    const bytes = new Uint8Array(arrayBuffer);
    const isGzipMagic = bytes.length >= 2 && bytes[0] === 0x1f && bytes[1] === 0x8b;
    if (!isGzipMagic && !fileName.toLowerCase().endsWith('.gz')) {
      return arrayBuffer;
    }
    if (typeof DecompressionStream === 'undefined') {
      throw new Error('Browser does not support DecompressionStream for .nii.gz');
    }
    const ds = new DecompressionStream('gzip');
    const stream = new Response(arrayBuffer).body.pipeThrough(ds);
    return await new Response(stream).arrayBuffer();
  }

  async function parseNiftiFilePreview(file) {
    try {
      const rawBuf = await file.arrayBuffer();
      const buf = await decompressGzipIfNeeded(rawBuf, file.name);
      const view = new DataView(buf);

      let littleEndian = true;
      let sizeofHdr = view.getInt32(0, true);
      if (sizeofHdr !== 348) {
        sizeofHdr = view.getInt32(0, false);
        if (sizeofHdr === 348) {
          littleEndian = false;
        } else {
          throw new Error('Invalid NIfTI-1 header');
        }
      }

      const nx = view.getInt16(42, littleEndian);
      const ny = view.getInt16(44, littleEndian);
      const nz = Math.max(1, view.getInt16(46, littleEndian));
      const datatype = view.getInt16(70, littleEndian);
      const voxOffset = Math.max(352, Math.floor(view.getFloat32(108, littleEndian)));
      const sclSlope = view.getFloat32(112, littleEndian) || 1;
      const sclInter = view.getFloat32(116, littleEndian) || 0;

      const midZ = Math.floor(nz / 2);
      const slicePixels = nx * ny;
      const sliceData = new Float32Array(slicePixels);

      const bytesPerVoxel =
        datatype === 2 ? 1 : datatype === 4 || datatype === 512 ? 2 : datatype === 64 ? 8 : 4;
      const startByte = voxOffset + midZ * slicePixels * bytesPerVoxel;

      for (let i = 0; i < slicePixels; i++) {
        const offset = startByte + i * bytesPerVoxel;
        if (offset + bytesPerVoxel > buf.byteLength) break;
        let val = 0;
        switch (datatype) {
          case 2:
            val = view.getUint8(offset);
            break;
          case 4:
            val = view.getInt16(offset, littleEndian);
            break;
          case 8:
            val = view.getInt32(offset, littleEndian);
            break;
          case 16:
            val = view.getFloat32(offset, littleEndian);
            break;
          case 64:
            val = view.getFloat64(offset, littleEndian);
            break;
          case 512:
            val = view.getUint16(offset, littleEndian);
            break;
          default:
            val = view.getInt16(offset, littleEndian);
        }
        sliceData[i] = val * sclSlope + sclInter;
      }

      const dataUrl = normalizeFloatArrayTo256DataUrl(sliceData, nx, ny, true);
      return {
        dataUrl,
        sliceIndex: midZ,
        totalSlices: nz,
        dimensions: `${nx}×${ny}×${nz}`,
      };
    } catch (_) {
      return {
        dataUrl: createPlaceholderScanDataUrl('BRAIN MRI NIfTI', file.name),
        sliceIndex: 77,
        totalSlices: 155,
        dimensions: '240×240×155',
      };
    }
  }

  async function parseDicomFilePreview(file) {
    try {
      const buf = await file.arrayBuffer();
      const view = new DataView(buf);
      const bytes = new Uint8Array(buf);

      let offset = 0;
      if (
        bytes.length > 132 &&
        bytes[128] === 0x44 &&
        bytes[129] === 0x49 &&
        bytes[130] === 0x43 &&
        bytes[131] === 0x4d
      ) {
        offset = 132;
      }

      let rows = 0;
      let cols = 0;
      let bitsAllocated = 16;
      let pixelRep = 0;
      let winCenter = null;
      let winWidth = null;
      let rescaleSlope = 1;
      let rescaleIntercept = 0;
      let pixelDataOffset = -1;
      let isEncapsulated = false;

      const explicitVRs = new Set([
        'AE', 'AS', 'AT', 'CS', 'DA', 'DS', 'DT', 'FL', 'FD', 'IS', 'LO',
        'LT', 'OB', 'OD', 'OF', 'OL', 'OW', 'PN', 'SH', 'SL', 'SQ', 'SS',
        'ST', 'TM', 'UC', 'UI', 'UL', 'UN', 'UR', 'US', 'UT',
      ]);
      const longVRs = new Set(['OB', 'OD', 'OF', 'OL', 'OW', 'SQ', 'UC', 'UR', 'UT', 'UN']);

      const readAscii = (start, len) => {
        let s = '';
        for (let i = 0; i < len && start + i < bytes.length; i++) {
          const c = bytes[start + i];
          if (c === 0) break;
          s += String.fromCharCode(c);
        }
        return s.trim();
      };

      while (offset + 8 <= bytes.length) {
        const group = view.getUint16(offset, true);
        const elem = view.getUint16(offset + 2, true);
        const vrCandidate = String.fromCharCode(bytes[offset + 4], bytes[offset + 5]);

        let vr = '';
        let valLen = 0;
        let valOffset = 0;

        if (explicitVRs.has(vrCandidate)) {
          vr = vrCandidate;
          if (longVRs.has(vr)) {
            valLen = view.getUint32(offset + 8, true);
            valOffset = offset + 12;
          } else {
            valLen = view.getUint16(offset + 6, true);
            valOffset = offset + 8;
          }
        } else {
          valLen = view.getUint32(offset + 4, true);
          valOffset = offset + 8;
        }

        if (group === 0x7fe0 && elem === 0x0010) {
          if (valLen === 0xffffffff) {
            isEncapsulated = true;
          } else {
            pixelDataOffset = valOffset;
          }
          break;
        }

        if (valLen === 0xffffffff) {
          offset = valOffset;
          continue;
        }

        if (group === 0x0028) {
          if (elem === 0x0010 && valLen >= 2) rows = view.getUint16(valOffset, true);
          else if (elem === 0x0011 && valLen >= 2) cols = view.getUint16(valOffset, true);
          else if (elem === 0x0100 && valLen >= 2) bitsAllocated = view.getUint16(valOffset, true);
          else if (elem === 0x0103 && valLen >= 2) pixelRep = view.getUint16(valOffset, true);
          else if (elem === 0x1050) {
            const wc = parseFloat(readAscii(valOffset, valLen).split('\\')[0]);
            if (Number.isFinite(wc)) winCenter = wc;
          } else if (elem === 0x1051) {
            const ww = parseFloat(readAscii(valOffset, valLen).split('\\')[0]);
            if (Number.isFinite(ww) && ww > 0) winWidth = ww;
          } else if (elem === 0x1052) {
            const ri = parseFloat(readAscii(valOffset, valLen));
            if (Number.isFinite(ri)) rescaleIntercept = ri;
          } else if (elem === 0x1053) {
            const rs = parseFloat(readAscii(valOffset, valLen));
            if (Number.isFinite(rs)) rescaleSlope = rs;
          }
        }

        offset = valOffset + valLen;
      }

      if (isEncapsulated || pixelDataOffset < 0 || rows <= 0 || cols <= 0) {
        return {
          dataUrl: createPlaceholderScanDataUrl('DICOM MAMMOGRAM', file.name),
          dimensions: rows && cols ? `${cols}×${rows}` : 'Compressed DICOM',
        };
      }

      const totalPixels = rows * cols;
      const floatArr = new Float32Array(totalPixels);
      const is16Bit = bitsAllocated > 8;

      for (let i = 0; i < totalPixels; i++) {
        const pOff = pixelDataOffset + i * (is16Bit ? 2 : 1);
        if (pOff + (is16Bit ? 1 : 0) >= bytes.length) break;
        let raw = is16Bit
          ? pixelRep === 1
            ? view.getInt16(pOff, true)
            : view.getUint16(pOff, true)
          : bytes[pOff];
        raw = raw * rescaleSlope + rescaleIntercept;
        if (winCenter !== null && winWidth !== null) {
          const low = winCenter - winWidth / 2;
          const high = winCenter + winWidth / 2;
          raw = Math.max(low, Math.min(high, raw));
        }
        floatArr[i] = raw;
      }

      const dataUrl = normalizeFloatArrayTo256DataUrl(floatArr, cols, rows, false);
      return {
        dataUrl,
        dimensions: `${cols}×${rows}`,
      };
    } catch (_) {
      return {
        dataUrl: createPlaceholderScanDataUrl('DICOM MAMMOGRAM', file.name),
        dimensions: 'DICOM',
      };
    }
  }

  function createPlaceholderScanDataUrl(label, subtitle) {
    const c = document.createElement('canvas');
    c.width = 256;
    c.height = 256;
    const ctx = c.getContext('2d');
    ctx.fillStyle = '#050914';
    ctx.fillRect(0, 0, 256, 256);

    ctx.strokeStyle = 'rgba(52, 211, 153, 0.35)';
    ctx.lineWidth = 1.5;
    ctx.strokeRect(16, 16, 224, 224);

    ctx.fillStyle = '#34d399';
    ctx.font = 'bold 13px Inter, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText(label, 128, 118);

    ctx.fillStyle = '#94a3b8';
    ctx.font = '11px Inter, sans-serif';
    const shortName = subtitle.length > 28 ? `${subtitle.slice(0, 25)}...` : subtitle;
    ctx.fillText(shortName, 128, 140);
    return c.toDataURL('image/png');
  }

  function createNoGroundTruthDataUrl() {
    const c = document.createElement('canvas');
    c.width = 256;
    c.height = 256;
    const ctx = c.getContext('2d');
    ctx.fillStyle = '#040812';
    ctx.fillRect(0, 0, 256, 256);

    ctx.strokeStyle = 'rgba(148, 163, 184, 0.22)';
    ctx.setLineDash([5, 5]);
    ctx.strokeRect(20, 20, 216, 216);
    ctx.setLineDash([]);

    ctx.fillStyle = '#94a3b8';
    ctx.font = '600 12px Inter, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('No Ground Truth Matched', 128, 122);
    ctx.fillStyle = '#64748b';
    ctx.font = '10px Inter, sans-serif';
    ctx.fillText('Place .xml / .seg.nii in ground_truth/', 128, 142);
    return c.toDataURL('image/png');
  }

  function loadImageElement(src) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = reject;
      img.src = src;
    });
  }

  // Composite main_3.py's convolution_analysis (branch1, branch2, branch3) into a 6-panel grid
  async function buildAdaptivePdcCompositeGrid(convAnalysis) {
    if (!convAnalysis || !convAnalysis.branch1 || !convAnalysis.branch2 || !convAnalysis.branch3) {
      return null;
    }

    const panels = [
      {
        title: 'Branch 1 • d=1 (3×3)',
        gray: convAnalysis.branch1[0]?.grayscale_image,
        heat: convAnalysis.branch1[0]?.heatmap_image,
      },
      {
        title: 'Branch 2 • d=2 (5×5)',
        gray: (convAnalysis.branch2[1] || convAnalysis.branch2[0])?.grayscale_image,
        heat: (convAnalysis.branch2[1] || convAnalysis.branch2[0])?.heatmap_image,
      },
      {
        title: 'Branch 3 • d=3 (7×7)',
        gray: (convAnalysis.branch3[2] || convAnalysis.branch3[0])?.grayscale_image,
        heat: (convAnalysis.branch3[2] || convAnalysis.branch3[0])?.heatmap_image,
      },
    ];

    if (!panels[0].gray) return null;

    const cell = 220;
    const pad = 12;
    const labelH = 22;
    const w = pad * 4 + cell * 3;
    const h = pad * 3 + (cell + labelH) * 2;

    const canvas = document.createElement('canvas');
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext('2d');

    ctx.fillStyle = '#040812';
    ctx.fillRect(0, 0, w, h);

    for (let col = 0; col < 3; col++) {
      const x = pad + col * (cell + pad);
      const p = panels[col];

      // Top row: Grayscale + Blue 3x3 taps + Red X
      ctx.fillStyle = '#34d399';
      ctx.font = 'bold 12px Inter, sans-serif';
      ctx.fillText(p.title, x, pad + 15);

      if (p.gray) {
        try {
          const gImg = await loadImageElement(p.gray);
          ctx.drawImage(gImg, x, pad + labelH, cell, cell);
        } catch (_) {}
      }

      // Bottom row: Heatmap activation
      const y2 = pad * 2 + cell + labelH;
      ctx.fillStyle = '#22d3ee';
      ctx.fillText(`${p.title} Activation`, x, y2 + 15);

      if (p.heat) {
        try {
          const hImg = await loadImageElement(p.heat);
          ctx.drawImage(hImg, x, y2 + labelH, cell, cell);
        } catch (_) {}
      }
    }

    return canvas.toDataURL('image/png');
  }

  async function computeOtsuDataFromDataUrl(dataUrl) {
    const img = await loadImageElement(dataUrl);
    const c = document.createElement('canvas');
    c.width = 256;
    c.height = 256;
    const ctx = c.getContext('2d');
    ctx.drawImage(img, 0, 0, 256, 256);
    const pixels = ctx.getImageData(0, 0, 256, 256).data;

    const hist = new Array(256).fill(0);
    const gray = new Uint8Array(256 * 256);
    for (let i = 0; i < 256 * 256; i++) {
      const g = Math.round(
        0.299 * pixels[i * 4] + 0.587 * pixels[i * 4 + 1] + 0.114 * pixels[i * 4 + 2]
      );
      gray[i] = g;
      hist[g]++;
    }

    const total = 256 * 256;
    let sum = 0;
    for (let t = 0; t < 256; t++) sum += t * hist[t];

    let sumB = 0;
    let wB = 0;
    let maxVar = -1;
    let threshold = 128;

    for (let t = 0; t < 256; t++) {
      wB += hist[t];
      if (wB === 0) continue;
      const wF = total - wB;
      if (wF === 0) break;

      sumB += t * hist[t];
      const mB = sumB / wB;
      const mF = (sum - sumB) / wF;
      const varBetween = wB * wF * (mB - mF) * (mB - mF);
      if (varBetween > maxVar) {
        maxVar = varBetween;
        threshold = t;
      }
    }

    return { threshold, gray };
  }

  function renderBinaryMaskToCanvas(canvas, grayArray, threshold, invert = false) {
    if (!canvas || !grayArray) return;
    canvas.width = 256;
    canvas.height = 256;
    const ctx = canvas.getContext('2d');
    const imgData = ctx.createImageData(256, 256);
    const out = imgData.data;

    for (let i = 0; i < 256 * 256; i++) {
      const isForeground = grayArray[i] >= threshold;
      const val = invert ? (isForeground ? 0 : 255) : isForeground ? 255 : 0;
      const idx = i * 4;
      out[idx] = val;
      out[idx + 1] = val;
      out[idx + 2] = val;
      out[idx + 3] = 255;
    }
    ctx.putImageData(imgData, 0, 0);
  }

  async function computeLesionMorphometry(maskDataUrl) {
    if (!maskDataUrl) return null;
    try {
      const img = await loadImageElement(maskDataUrl);
      const c = document.createElement('canvas');
      c.width = 256;
      c.height = 256;
      const ctx = c.getContext('2d');
      ctx.drawImage(img, 0, 0, 256, 256);
      const data = ctx.getImageData(0, 0, 256, 256).data;

      const bin = new Uint8Array(256 * 256);
      let area = 0;
      let sumX = 0;
      let sumY = 0;
      let minX = 256;
      let minY = 256;
      let maxX = -1;
      let maxY = -1;

      for (let y = 0; y < 256; y++) {
        for (let x = 0; x < 256; x++) {
          const i = y * 256 + x;
          const r = data[i * 4];
          const g = data[i * 4 + 1];
          const b = data[i * 4 + 2];
          const isTumor = (r > 140 && g > 140 && b > 140) || (r > 160 && g < 90 && b < 90);
          if (isTumor) {
            bin[i] = 1;
            area++;
            sumX += x;
            sumY += y;
            if (x < minX) minX = x;
            if (x > maxX) maxX = x;
            if (y < minY) minY = y;
            if (y > maxY) maxY = y;
          }
        }
      }

      if (area === 0) {
        return {
          areaPx: 0,
          areaPct: '0.00%',
          bbox: 'None detected',
          centroid: '—',
          perimeter: 0,
        };
      }

      let perimeter = 0;
      for (let y = minY; y <= maxY; y++) {
        for (let x = minX; x <= maxX; x++) {
          const i = y * 256 + x;
          if (!bin[i]) continue;
          const top = y === 0 ? 0 : bin[(y - 1) * 256 + x];
          const bottom = y === 255 ? 0 : bin[(y + 1) * 256 + x];
          const left = x === 0 ? 0 : bin[y * 256 + (x - 1)];
          const right = x === 255 ? 0 : bin[y * 256 + (x + 1)];
          if (!top || !bottom || !left || !right) perimeter++;
        }
      }

      const pct = ((area / (256 * 256)) * 100).toFixed(2);
      const cx = (sumX / area).toFixed(1);
      const cy = (sumY / area).toFixed(1);
      const bw = maxX - minX + 1;
      const bh = maxY - minY + 1;

      return {
        areaPx: area,
        areaPct: `${pct}%`,
        bbox: `(${minX}, ${minY}, ${bw}, ${bh})`,
        centroid: `(${cx}, ${cy})`,
        perimeter,
      };
    } catch (_) {
      return null;
    }
  }

  // --------------------------------------------------------------------------
  // 6. ANALYSIS PAGE CONTROLLER (analysis.html)
  // --------------------------------------------------------------------------
  function detectBrainSequenceFromName(fileName) {
    const lower = fileName.toLowerCase();
    if (lower.includes('flair')) return 'flair';
    if (lower.includes('t1ce') || lower.includes('t1c') || lower.includes('t1gd')) return 't1ce';
    if (/(^|[_\-.])t2([_\-.]|$)/.test(lower)) return 't2';
    return null;
  }

  function updateBrainStagingTrayUI() {
    const slots = ['flair', 't1ce', 't2'];
    let count = 0;

    slots.forEach((slot) => {
      const file = state.stagedBrain[slot];
      const card = document.getElementById(`slot-card-${slot}`);
      const label = document.getElementById(`slot-file-${slot}`);
      const clearBtn = document.querySelector(`[data-clear-slot="${slot}"]`);

      if (file) {
        count++;
        if (card) card.classList.add('loaded');
        if (label) label.textContent = file.name;
        if (clearBtn) clearBtn.classList.remove('hidden-stage');
      } else {
        if (card) card.classList.remove('loaded');
        if (label) label.textContent = `Not loaded (*${slot}*.nii.gz)`;
        if (clearBtn) clearBtn.classList.add('hidden-stage');
      }
    });

    const progText = document.getElementById('staging-progress-text');
    const clearAllTrayBtn = document.getElementById('clear-staging-btn');
    const processBtn = document.getElementById('process-brain-tray-btn');

    if (progText) {
      progText.textContent =
        count === 3
          ? '3 / 3 sequences staged — ready for multi-modal Brain MRI fusion'
          : `${count} / 3 sequences staged (drop individually or together)`;
    }
    if (clearAllTrayBtn) {
      clearAllTrayBtn.classList.toggle('hidden-stage', count === 0);
    }
    if (processBtn) {
      processBtn.disabled = count < 3;
    }
  }

  async function processBreastDicomFile(file) {
    const statusText = document.getElementById('file-status-text');
    if (statusText) statusText.textContent = `Parsing Breast DICOM: ${file.name}...`;

    const preview = await parseDicomFilePreview(file);
    const otsu = await computeOtsuDataFromDataUrl(preview.dataUrl);

    // main_3.py expects field name: "file"
    const formData = new FormData();
    formData.append('file', file);

    if (statusText) statusText.textContent = `Running AI models on ${file.name}...`;
    const resp = await callSegmentBackend(formData);
    const backendData = resp && resp.success ? resp : null;

    if (backendData && backendData.convolution_analysis) {
      backendData._pdcGridUrl = await buildAdaptivePdcCompositeGrid(
        backendData.convolution_analysis
      );
    }

    const finalInputUrl =
      backendData && backendData.original_image ? backendData.original_image : preview.dataUrl;
    const finalOtsu =
      backendData && backendData.original_image
        ? await computeOtsuDataFromDataUrl(finalInputUrl)
        : otsu;

    const scanRecord = {
      id: `breast_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
      modality: 'breast',
      title: file.name,
      sliceLabel: '2D Mammogram',
      dimensions: preview.dimensions,
      inputDataUrl: finalInputUrl,
      otsuThreshold: finalOtsu.threshold,
      gtDataUrl:
        backendData && backendData.ground_truth_image
          ? backendData.ground_truth_image
          : createNoGroundTruthDataUrl(),
      gtSource: (backendData && backendData.ground_truth_source) || null,
      hasRealGt: Boolean(backendData && backendData.ground_truth_image),
      backendData,
    };

    state.scans.push(scanRecord);
    state.activeIndex = state.scans.length - 1;
    saveSessionState();
    renderAnalysisWorkspace();

    if (statusText) {
      statusText.textContent = backendData
        ? `Completed AI inference for ${file.name}`
        : `Parsed ${file.name} (Offline Otsu Mode)`;
    }
  }

  async function processStagedBrainSet() {
    const { flair, t1ce, t2 } = state.stagedBrain;
    if (!flair || !t1ce || !t2) return;

    const statusText = document.getElementById('file-status-text');
    const processBtn = document.getElementById('process-brain-tray-btn');
    if (processBtn) processBtn.disabled = true;
    if (statusText) statusText.textContent = 'Parsing 3-sequence Brain MRI NIfTI volumes...';

    const preview = await parseNiftiFilePreview(flair);
    const otsu = await computeOtsuDataFromDataUrl(preview.dataUrl);

    // main_3.py expects field names: "flair", "t1ce", "t2"
    const formData = new FormData();
    formData.append('flair', flair);
    formData.append('t1ce', t1ce);
    formData.append('t2', t2);

    if (statusText) statusText.textContent = 'Running multi-modal Brain MRI inference...';
    const resp = await callSegmentBackend(formData);
    const backendData = resp && resp.success ? resp : null;

    if (backendData && backendData.convolution_analysis) {
      backendData._pdcGridUrl = await buildAdaptivePdcCompositeGrid(
        backendData.convolution_analysis
      );
    }

    const finalInputUrl =
      backendData && backendData.original_image ? backendData.original_image : preview.dataUrl;
    const syncedSliceIdx =
      backendData && typeof backendData.slice_index === 'number'
        ? backendData.slice_index
        : preview.sliceIndex;
    const finalOtsu =
      backendData && backendData.original_image
        ? await computeOtsuDataFromDataUrl(finalInputUrl)
        : otsu;

    const caseTitle = flair.name.replace(/[_-]?flair\.nii(\.gz)?$/i, '') || flair.name;

    const scanRecord = {
      id: `brain_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
      modality: 'brain',
      title: `${caseTitle} (FLAIR + T1ce + T2)`,
      sliceLabel: `Axial Slice ${syncedSliceIdx}`,
      dimensions: preview.dimensions,
      inputDataUrl: finalInputUrl,
      otsuThreshold: finalOtsu.threshold,
      gtDataUrl:
        backendData && backendData.ground_truth_image
          ? backendData.ground_truth_image
          : createNoGroundTruthDataUrl(),
      gtSource: (backendData && backendData.ground_truth_source) || null,
      hasRealGt: Boolean(backendData && backendData.ground_truth_image),
      backendData,
    };

    state.scans.push(scanRecord);
    state.activeIndex = state.scans.length - 1;
    saveSessionState();
    renderAnalysisWorkspace();

    if (processBtn) processBtn.disabled = false;
    if (statusText) {
      statusText.textContent = backendData
        ? `Completed Brain MRI inference (Slice ${syncedSliceIdx})`
        : `Parsed Brain MRI (Slice ${syncedSliceIdx}, Offline Otsu Mode)`;
    }
  }

  async function handleIncomingFiles(fileList) {
    const files = Array.from(fileList || []);
    if (files.length === 0) return;

    const dicomFiles = [];
    const niftiFiles = [];

    files.forEach((f) => {
      const lower = f.name.toLowerCase();
      if (lower.endsWith('.dcm')) {
        dicomFiles.push(f);
      } else if (lower.endsWith('.nii') || lower.endsWith('.nii.gz') || lower.endsWith('.gz')) {
        niftiFiles.push(f);
      }
    });

    for (const dcm of dicomFiles) {
      await processBreastDicomFile(dcm);
    }

    if (niftiFiles.length > 0) {
      niftiFiles.forEach((nf) => {
        const detected = detectBrainSequenceFromName(nf.name);
        if (detected) {
          state.stagedBrain[detected] = nf;
        } else if (state.pendingSlotTarget) {
          state.stagedBrain[state.pendingSlotTarget] = nf;
        } else {
          const emptySlot = ['flair', 't1ce', 't2'].find((s) => !state.stagedBrain[s]);
          if (emptySlot) state.stagedBrain[emptySlot] = nf;
        }
      });
      state.pendingSlotTarget = null;
      updateBrainStagingTrayUI();

      if (state.stagedBrain.flair && state.stagedBrain.t1ce && state.stagedBrain.t2) {
        await processStagedBrainSet();
      } else {
        const statusText = document.getElementById('file-status-text');
        const missing = ['flair', 't1ce', 't2']
          .filter((s) => !state.stagedBrain[s])
          .map((s) => s.toUpperCase());
        if (statusText) {
          statusText.textContent = `Staged NIfTI file(s). Still need: ${missing.join(', ')}`;
        }
      }
    }
  }

  async function renderAnalysisWorkspace() {
    const emptyState = document.getElementById('analysis-empty-state');
    const workspace = document.getElementById('analysis-workspace');
    const queueBox = document.getElementById('uploaded-queue-box');
    const queueCountBadge = document.getElementById('queue-count-badge');
    const queueList = document.getElementById('queue-list');
    const multiBar = document.getElementById('multi-file-bar');
    const multiTabs = document.getElementById('multi-file-tabs');

    if (!emptyState || !workspace) return;

    if (state.scans.length === 0) {
      emptyState.classList.remove('hidden-stage');
      workspace.classList.add('hidden-stage');
      if (queueBox) queueBox.classList.add('hidden-stage');
      return;
    }

    emptyState.classList.add('hidden-stage');
    workspace.classList.remove('hidden-stage');

    if (queueBox && queueList && queueCountBadge) {
      queueBox.classList.remove('hidden-stage');
      queueCountBadge.textContent = `${state.scans.length} scan${state.scans.length > 1 ? 's' : ''}`;
      queueList.innerHTML = state.scans
        .map(
          (s, i) =>
            `<span class="queue-chip">${i + 1}. ${s.modality.toUpperCase()} • ${s.title}</span>`
        )
        .join('');
    }

    if (multiBar && multiTabs) {
      multiBar.classList.toggle('hidden-stage', state.scans.length <= 1);
      multiTabs.innerHTML = state.scans
        .map(
          (s, i) =>
            `<button type="button" class="file-tab-pill ${
              i === state.activeIndex ? 'active' : ''
            }" data-scan-idx="${i}">${s.title}</button>`
        )
        .join('');
    }

    const active = state.scans[state.activeIndex];
    if (!active) return;

    const modalityBadge = document.getElementById('modality-badge');
    const activeTitle = document.getElementById('active-file-title');
    const sliceChip = document.getElementById('slice-info-chip');
    const sliceCounter = document.getElementById('slice-counter');
    const parsedImg = document.getElementById('parsed-scan-img');
    const parsedNote = document.getElementById('parsed-scan-note');
    const gtImg = document.getElementById('gt-preview-img');
    const gtBadge = document.getElementById('gt-badge');
    const gtNote = document.getElementById('gt-footer-note');
    const slider = document.getElementById('otsu-slider');
    const otsuDisplay = document.getElementById('otsu-val-display');
    const maskCanvas = document.getElementById('binary-mask-canvas');

    if (modalityBadge) {
      modalityBadge.textContent =
        active.modality === 'brain' ? 'BRAIN MRI (3-CHANNEL)' : 'BREAST MAMMOGRAM (DICOM)';
    }
    if (activeTitle) activeTitle.textContent = active.title;
    if (sliceChip) sliceChip.textContent = active.sliceLabel;
    if (sliceCounter) sliceCounter.textContent = active.sliceLabel;
    if (parsedNote) {
      parsedNote.textContent = `256×256 Normalized (${active.dimensions || 'Standard'})`;
    }

    if (parsedImg) {
      parsedImg.src = active.inputDataUrl;
      triggerDiagnosticFlicker(parsedImg);
    }

    if (gtImg) {
      gtImg.src = active.gtDataUrl;
      triggerDiagnosticFlicker(gtImg);
    }
    if (gtBadge) {
      gtBadge.textContent = active.hasRealGt ? 'Matched GT' : 'Unlabeled';
    }
    if (gtNote) {
      gtNote.textContent = active.gtSource
        ? active.gtSource
        : active.hasRealGt
        ? 'Matched dataset ground truth'
        : 'No reference annotation found in ground_truth/';
    }

    const otsuData = await computeOtsuDataFromDataUrl(active.inputDataUrl);
    active._cachedGray = otsuData.gray;
    const thresh =
      typeof active.otsuThreshold === 'number' ? active.otsuThreshold : otsuData.threshold;

    if (slider) slider.value = String(thresh);
    if (otsuDisplay) otsuDisplay.textContent = String(thresh);
    renderBinaryMaskToCanvas(maskCanvas, active._cachedGray, thresh, state.maskInvert);
  }

  function initAnalysisPage() {
    loadSessionState();
    checkBackendStatus();
    updateBrainStagingTrayUI();
    renderAnalysisWorkspace();

    const fileInput = document.getElementById('file-input');
    const singleSeqInput = document.getElementById('single-seq-input');
    const browseBtn = document.getElementById('browse-btn');
    const dropzone = document.getElementById('dropzone');
    const clearStagingBtn = document.getElementById('clear-staging-btn');
    const processTrayBtn = document.getElementById('process-brain-tray-btn');
    const clearAllBtn = document.getElementById('clear-all-btn');
    const slider = document.getElementById('otsu-slider');
    const otsuDisplay = document.getElementById('otsu-val-display');
    const btnWhite = document.getElementById('btn-mask-white');
    const btnBlack = document.getElementById('btn-mask-black');

    if (browseBtn && fileInput) {
      browseBtn.addEventListener('click', () => fileInput.click());
      fileInput.addEventListener('change', (e) => {
        handleIncomingFiles(e.target.files);
        fileInput.value = '';
      });
    }

    document.querySelectorAll('[data-seq-slot]').forEach((btn) => {
      btn.addEventListener('click', () => {
        state.pendingSlotTarget = btn.getAttribute('data-seq-slot');
        if (singleSeqInput) singleSeqInput.click();
      });
    });

    if (singleSeqInput) {
      singleSeqInput.addEventListener('change', (e) => {
        const file = e.target.files && e.target.files[0];
        if (file && state.pendingSlotTarget) {
          state.stagedBrain[state.pendingSlotTarget] = file;
          state.pendingSlotTarget = null;
          updateBrainStagingTrayUI();
          if (state.stagedBrain.flair && state.stagedBrain.t1ce && state.stagedBrain.t2) {
            processStagedBrainSet();
          }
        }
        singleSeqInput.value = '';
      });
    }

    document.querySelectorAll('[data-clear-slot]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const slot = btn.getAttribute('data-clear-slot');
        if (slot && state.stagedBrain[slot]) {
          state.stagedBrain[slot] = null;
          updateBrainStagingTrayUI();
        }
      });
    });

    if (clearStagingBtn) {
      clearStagingBtn.addEventListener('click', () => {
        state.stagedBrain = { flair: null, t1ce: null, t2: null };
        updateBrainStagingTrayUI();
      });
    }

    if (processTrayBtn) {
      processTrayBtn.addEventListener('click', () => processStagedBrainSet());
    }

    if (dropzone) {
      ['dragenter', 'dragover'].forEach((evt) => {
        dropzone.addEventListener(evt, (e) => {
          e.preventDefault();
          dropzone.classList.add('drag-active');
        });
      });
      ['dragleave', 'drop'].forEach((evt) => {
        dropzone.addEventListener(evt, (e) => {
          e.preventDefault();
          dropzone.classList.remove('drag-active');
        });
      });
      dropzone.addEventListener('drop', (e) => {
        if (e.dataTransfer && e.dataTransfer.files) {
          handleIncomingFiles(e.dataTransfer.files);
        }
      });
    }

    document.addEventListener('click', (e) => {
      const tab = e.target.closest('#multi-file-tabs .file-tab-pill');
      if (!tab) return;
      const idx = parseInt(tab.getAttribute('data-scan-idx') || '0', 10);
      if (Number.isFinite(idx) && state.scans[idx]) {
        state.activeIndex = idx;
        saveSessionState();
        renderAnalysisWorkspace();
      }
    });

    if (slider) {
      slider.addEventListener('input', () => {
        const active = state.scans[state.activeIndex];
        const val = parseInt(slider.value, 10);
        if (otsuDisplay) otsuDisplay.textContent = String(val);
        if (active) {
          active.otsuThreshold = val;
          saveSessionState();
          const maskCanvas = document.getElementById('binary-mask-canvas');
          renderBinaryMaskToCanvas(maskCanvas, active._cachedGray, val, state.maskInvert);
        }
      });
    }

    if (btnWhite && btnBlack) {
      btnWhite.addEventListener('click', () => {
        state.maskInvert = false;
        btnWhite.classList.add('active');
        btnBlack.classList.remove('active');
        const active = state.scans[state.activeIndex];
        if (active && active._cachedGray) {
          renderBinaryMaskToCanvas(
            document.getElementById('binary-mask-canvas'),
            active._cachedGray,
            active.otsuThreshold,
            false
          );
        }
      });

      btnBlack.addEventListener('click', () => {
        state.maskInvert = true;
        btnBlack.classList.add('active');
        btnWhite.classList.remove('active');
        const active = state.scans[state.activeIndex];
        if (active && active._cachedGray) {
          renderBinaryMaskToCanvas(
            document.getElementById('binary-mask-canvas'),
            active._cachedGray,
            active.otsuThreshold,
            true
          );
        }
      });
    }

    if (clearAllBtn) {
      clearAllBtn.addEventListener('click', () => {
        state.scans = [];
        state.activeIndex = 0;
        saveSessionState();
        renderAnalysisWorkspace();
        const statusText = document.getElementById('file-status-text');
        if (statusText) statusText.textContent = 'Queue cleared — ready for new scans';
      });
    }
  }

  // --------------------------------------------------------------------------
  // 7. EXAMINE PAGE CONTROLLER (examine.html)
  // --------------------------------------------------------------------------
  const MODEL_CONFIG = {
    normal: {
      backendKey: 'normal',
      archName: 'Basic CNN',
      caption:
        'Normal Analysis: Basic CNN lightweight encoder-decoder baseline highlights coarse tumor probability regions.',
      legendIntro: 'Visual color codes for Basic CNN baseline localization:',
      legend: [
        {
          swatch: 'ROI',
          bg: 'rgba(244, 63, 94, 0.22)',
          color: '#fb7185',
          title: 'Red Probability Overlay',
          desc: 'Translucent crimson region marking pixels with CNN tumor activation > 0.50.',
        },
        {
          swatch: '1/0',
          bg: 'rgba(248, 250, 252, 0.14)',
          color: '#f8fafc',
          title: 'Binary Segmentation Mask',
          desc: 'Thresholded white foreground mask representing predicted lesion extent.',
        },
        {
          swatch: 'BBox',
          bg: 'rgba(52, 211, 153, 0.18)',
          color: '#34d399',
          title: 'Bounding Box Localization',
          desc: 'Toggle "View: Bounding Box" above to inspect the tight enclosing detection frame.',
        },
      ],
    },
    seg: {
      backendKey: 'segmentation',
      archName: 'U-Net++ (ResNet34)',
      caption:
        'Segmentation Analysing: Nested dense skip pathways with ResNet34 encoder delineate fine lesion margins.',
      legendIntro: 'Visual color codes for U-Net++ dense boundary segmentation:',
      legend: [
        {
          swatch: 'SEG',
          bg: 'rgba(244, 63, 94, 0.24)',
          color: '#fb7185',
          title: 'Mapped Boundary Overlay',
          desc: 'High-resolution crimson contour overlay fused onto the anatomical scan.',
        },
        {
          swatch: 'MASK',
          bg: 'rgba(248, 250, 252, 0.14)',
          color: '#f8fafc',
          title: 'Refined Binary Mask',
          desc: 'Pixel-level tumor mask used to compute Dice F1, TP/FP/FN/TN, and morphometry.',
        },
        {
          swatch: 'GT',
          bg: 'rgba(34, 211, 238, 0.18)',
          color: '#22d3ee',
          title: 'Ground Truth Comparison',
          desc: 'Side-by-side reference annotation (.xml / .seg.nii) for overlap verification.',
        },
      ],
    },
    patch: {
      backendKey: 'patching',
      archName: 'AdaptivePDC (Dilated)',
      caption:
        'Patching Analysis: 3 parallel dilated branches (d = 1, 2, 3) sample multi-scale context without pooling loss. Click the 6-map grid to zoom.',
      legendIntro: 'Visual markers inside the AdaptivePDC 6-panel feature grid:',
      legend: [
        {
          swatch: '×',
          bg: 'rgba(244, 63, 94, 0.25)',
          color: '#fb7185',
          title: 'Red × Sampling Center',
          desc: 'Peak lesion activation coordinate where each 3×3 dilated kernel is anchored.',
        },
        {
          swatch: '3×3',
          bg: 'rgba(59, 130, 246, 0.25)',
          color: '#60a5fa',
          title: 'Blue Kernel Sampling Taps',
          desc: '9 spatial neighbor points sampled at dilation rates d=1 (3×3), d=2 (5×5), and d=3 (7×7).',
        },
        {
          swatch: 'MAP',
          bg: 'rgba(245, 158, 11, 0.22)',
          color: '#fbbf24',
          title: 'Branch Activation Heatmaps',
          desc: 'Bottom row displays normalized feature responses extracted by each dilated branch.',
        },
      ],
    },
  };

  function getBackendModelEntry(scan, uiModelKey) {
    if (!scan || !scan.backendData || !scan.backendData.models) return null;
    const bKey = MODEL_CONFIG[uiModelKey]?.backendKey;
    return bKey ? scan.backendData.models[bKey] : null;
  }

  async function drawImageUrlToCanvas(canvas, dataUrl, fallbackLabel = null) {
    if (!canvas) return;
    canvas.width = 256;
    canvas.height = 256;
    const ctx = canvas.getContext('2d');
    if (dataUrl) {
      try {
        const img = await loadImageElement(dataUrl);
        ctx.clearRect(0, 0, 256, 256);
        ctx.drawImage(img, 0, 0, 256, 256);
        return;
      } catch (_) {}
    }
    ctx.fillStyle = '#040812';
    ctx.fillRect(0, 0, 256, 256);
    ctx.fillStyle = '#94a3b8';
    ctx.font = '600 11px Inter, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText(fallbackLabel || 'Output Unavailable', 128, 128);
  }

  async function drawOtsuFallbackOverlay(canvas, inputUrl, grayArray, threshold) {
    if (!canvas) return;
    canvas.width = 256;
    canvas.height = 256;
    const ctx = canvas.getContext('2d');
    const img = await loadImageElement(inputUrl);
    ctx.drawImage(img, 0, 0, 256, 256);

    const imgData = ctx.getImageData(0, 0, 256, 256);
    const d = imgData.data;
    for (let i = 0; i < 256 * 256; i++) {
      if (grayArray[i] >= threshold) {
        d[i * 4] = Math.min(255, Math.round(d[i * 4] * 0.45 + 244 * 0.55));
        d[i * 4 + 1] = Math.round(d[i * 4 + 1] * 0.45);
        d[i * 4 + 2] = Math.round(d[i * 4 + 2] * 0.45 + 63 * 0.55);
      }
    }
    ctx.putImageData(imgData, 0, 0);
  }

  function updateModelStatusDots(scan) {
    const isBrain = scan && scan.modality === 'brain';
    const readyMap = {
      normal: Boolean(state.segModelsReady.basic_cnn),
      seg: Boolean(isBrain ? state.segModelsReady.brain : state.segModelsReady.breast),
      patch: Boolean(
        isBrain ? state.segModelsReady.brain : state.segModelsReady.breast_pdc_analysis
      ),
    };

    ['normal', 'seg', 'patch'].forEach((m) => {
      const dot = document.getElementById(`status-dot-${m}`);
      if (!dot) return;
      const entry = getBackendModelEntry(scan, m);
      const isReady = Boolean(entry || readyMap[m]);

      dot.classList.remove('ready', 'missing');
      if (state.backendOnline || (scan && scan.backendData)) {
        dot.classList.add(isReady ? 'ready' : 'missing');
      }
    });
  }

  function updateAllModelsSummaryStrip(scan) {
    ['normal', 'seg', 'patch'].forEach((m) => {
      const card = document.getElementById(`summary-card-${m}`);
      const diceEl = document.getElementById(`summary-dice-${m}`);
      const subEl = document.getElementById(`summary-sub-${m}`);
      if (card) card.classList.toggle('active', state.activeModel === m);

      const mEntry = getBackendModelEntry(scan, m);
      const evalMetrics = mEntry?.evaluation_study?.metrics;

      if (mEntry) {
        if (m === 'patch') {
          if (diceEl) {
            diceEl.textContent =
              typeof evalMetrics?.dice === 'number'
                ? `Dice ${(evalMetrics.dice * 100).toFixed(1)}%`
                : '6 Maps Ready';
          }
          if (subEl) subEl.textContent = `${mEntry.area.toLocaleString()} px • Dilated d=1,2,3`;
        } else if (evalMetrics && typeof evalMetrics.dice === 'number') {
          if (diceEl) diceEl.textContent = `Dice ${(evalMetrics.dice * 100).toFixed(1)}%`;
          if (subEl) {
            subEl.textContent = `Acc ${(evalMetrics.accuracy * 100).toFixed(1)}% • Prec ${(
              evalMetrics.precision * 100
            ).toFixed(1)}%`;
          }
        } else {
          if (diceEl) diceEl.textContent = `${mEntry.area.toLocaleString()} px`;
          if (subEl) subEl.textContent = 'Inference Ready (No GT)';
        }
      } else {
        if (diceEl) diceEl.textContent = m === 'patch' ? '3 Branches' : 'Fallback';
      }
    });
  }

  async function renderExamineWorkspace() {
    const emptyState = document.getElementById('examine-empty-state');
    const workspace = document.getElementById('examine-workspace');
    if (!emptyState || !workspace) return;

    if (state.scans.length === 0) {
      emptyState.classList.remove('hidden-stage');
      workspace.classList.add('hidden-stage');
      return;
    }

    emptyState.classList.add('hidden-stage');
    workspace.classList.remove('hidden-stage');

    const scan = state.scans[state.activeIndex];
    if (!scan) return;

    const multiBar = document.getElementById('examine-multi-file-bar');
    const multiTabs = document.getElementById('examine-multi-file-tabs');
    if (multiBar && multiTabs) {
      multiBar.classList.toggle('hidden-stage', state.scans.length <= 1);
      multiTabs.innerHTML = state.scans
        .map(
          (s, i) =>
            `<button type="button" class="file-tab-pill ${
              i === state.activeIndex ? 'active' : ''
            }" data-exam-scan-idx="${i}">${s.title}</button>`
        )
        .join('');
    }

    const modBadge = document.getElementById('exam-modality-badge');
    const fileTitle = document.getElementById('exam-active-filename');
    const sliceBadge = document.getElementById('exam-slice-badge');
    const inputImg = document.getElementById('exam-input-img');
    const gtImg = document.getElementById('exam-gt-img');
    const gtBadge = document.getElementById('exam-gt-badge');

    if (modBadge) {
      modBadge.textContent =
        scan.modality === 'brain' ? 'BRAIN MRI (MULTI-MODAL)' : 'BREAST MAMMOGRAM (DICOM)';
    }
    if (fileTitle) fileTitle.textContent = scan.title;
    if (sliceBadge) sliceBadge.textContent = scan.sliceLabel;
    if (inputImg) inputImg.src = scan.inputDataUrl;
    if (gtImg) gtImg.src = scan.gtDataUrl;
    if (gtBadge) gtBadge.textContent = scan.hasRealGt ? 'Matched GT' : 'Unlabeled';

    updateModelStatusDots(scan);
    updateAllModelsSummaryStrip(scan);

    document.querySelectorAll('.model-switch-btn').forEach((btn) => {
      btn.classList.toggle('active', btn.getAttribute('data-model') === state.activeModel);
    });

    const cfg = MODEL_CONFIG[state.activeModel];
    const mEntry = getBackendModelEntry(scan, state.activeModel);

    const archChip = document.getElementById('active-arch-chip');
    const captionEl = document.getElementById('model-summary-caption');
    const perfPill = document.getElementById('perf-model-pill');
    const perfStatusText = document.getElementById('perf-status-text');

    if (archChip) archChip.textContent = mEntry?.label || cfg.archName;
    if (captionEl) captionEl.textContent = cfg.caption;
    if (perfPill) perfPill.textContent = mEntry?.label || cfg.archName;

    const bboxBtn = document.getElementById('btn-toggle-bbox');
    const hasBBox = Boolean(
      scan.modality === 'breast' && scan.backendData && scan.backendData.prediction_image
    );
    if (bboxBtn) {
      bboxBtn.classList.toggle('hidden-stage', !hasBBox);
      bboxBtn.textContent = state.showBBoxOverlay ? 'View: Bounding Box' : 'View: Red Overlay';
      bboxBtn.classList.toggle('active', state.showBBoxOverlay);
    }

    const overlayTitle = document.getElementById('exam-overlay-title');
    const overlayBadge = document.getElementById('exam-overlay-badge');
    const overlayCanvas = document.getElementById('exam-overlay-canvas');
    const maskTitle = document.getElementById('exam-mask-title');
    const maskBadge = document.getElementById('exam-mask-badge');
    const maskCanvas = document.getElementById('exam-mask-canvas');
    const maskStage = document.getElementById('exam-mask-stage');

    let maskUrlForMorphometry = null;

    if (mEntry) {
      if (perfStatusText) {
        perfStatusText.textContent = mEntry.evaluation_study?.available
          ? 'Verified against Ground Truth'
          : 'AI Inference Complete (No GT)';
      }

      const chosenOverlayUrl =
        state.showBBoxOverlay && hasBBox
          ? scan.backendData.prediction_image
          : mEntry.mapped_image;

      if (overlayTitle) {
        overlayTitle.textContent =
          state.showBBoxOverlay && hasBBox ? 'Tumor Bounding Box' : 'Predicted Overlay';
      }
      if (overlayBadge) {
        overlayBadge.textContent = state.showBBoxOverlay && hasBBox ? 'BBox ROI' : 'Red ROI';
      }
      await drawImageUrlToCanvas(overlayCanvas, chosenOverlayUrl);

      if (state.activeModel === 'patch') {
        if (maskTitle) maskTitle.textContent = 'AdaptivePDC 6-Map Grid';
        if (maskBadge) maskBadge.textContent = 'Click to Zoom';
        if (maskStage) maskStage.classList.add('clickable-stage');
        const gridUrl =
          scan.backendData?._pdcGridUrl ||
          scan.backendData?.pdc_analysis?.fused?.image ||
          mEntry.segmented_image;
        await drawImageUrlToCanvas(maskCanvas, gridUrl, 'PDC Grid Unavailable');
        maskUrlForMorphometry = mEntry.segmented_image;
      } else {
        if (maskTitle) maskTitle.textContent = 'Predicted Binary Mask';
        if (maskBadge) maskBadge.textContent = '256×256';
        if (maskStage) maskStage.classList.remove('clickable-stage');
        await drawImageUrlToCanvas(maskCanvas, mEntry.segmented_image);
        maskUrlForMorphometry = mEntry.segmented_image;
      }
    } else {
      const note = scan.backendData?.model_notes?.[cfg.backendKey];
      if (perfStatusText) {
        perfStatusText.textContent = note
          ? note
          : state.backendOnline
          ? 'Model Checkpoint Not Loaded'
          : 'Offline Otsu Fallback (Start Backend for AI)';
      }

      if (!scan._cachedGray) {
        const otsu = await computeOtsuDataFromDataUrl(scan.inputDataUrl);
        scan._cachedGray = otsu.gray;
      }

      if (overlayTitle) overlayTitle.textContent = 'Otsu Fallback Overlay';
      if (overlayBadge) overlayBadge.textContent = 'Offline ROI';
      await drawOtsuFallbackOverlay(
        overlayCanvas,
        scan.inputDataUrl,
        scan._cachedGray,
        scan.otsuThreshold
      );

      if (maskTitle) maskTitle.textContent = 'Otsu Fallback Mask';
      if (maskBadge) maskBadge.textContent = 'Offline';
      if (maskStage) maskStage.classList.remove('clickable-stage');
      renderBinaryMaskToCanvas(maskCanvas, scan._cachedGray, scan.otsuThreshold, false);
      maskUrlForMorphometry = maskCanvas.toDataURL('image/png');
    }

    // Update Metrics & Confusion Matrix (aligned with main_3.py binary_evaluation schema)
    const evalStudy = mEntry?.evaluation_study;
    const metrics = evalStudy?.available ? evalStudy.metrics : null;
    const counts = evalStudy?.available ? evalStudy.confusion_counts : null;

    const fmtPct = (v) => (typeof v === 'number' ? `${(v * 100).toFixed(2)}%` : 'N/A');
    const fmtInt = (v) => (typeof v === 'number' ? v.toLocaleString() : '—');

    document.getElementById('metric-acc').textContent = metrics ? fmtPct(metrics.accuracy) : 'N/A';
    document.getElementById('metric-prec').textContent = metrics ? fmtPct(metrics.precision) : 'N/A';
    document.getElementById('metric-rec').textContent = metrics
      ? fmtPct(metrics.recall_sensitivity)
      : 'N/A';
    document.getElementById('metric-dice').textContent = metrics ? fmtPct(metrics.dice) : 'N/A';

    document.getElementById('cm-tp').textContent = counts ? fmtInt(counts.true_positive) : '—';
    document.getElementById('cm-fp').textContent = counts ? fmtInt(counts.false_positive) : '—';
    document.getElementById('cm-fn').textContent = counts ? fmtInt(counts.false_negative) : '—';
    document.getElementById('cm-tn').textContent = counts ? fmtInt(counts.true_negative) : '—';

    // Update Geometric Lesion Morphometry
    const morph = await computeLesionMorphometry(maskUrlForMorphometry);
    if (morph) {
      document.getElementById('measure-area-px').textContent = `${morph.areaPx.toLocaleString()} px (${morph.areaPct})`;
      document.getElementById('measure-bbox').textContent = morph.bbox;
      document.getElementById('measure-centroid').textContent = morph.centroid;
      document.getElementById('measure-perimeter').textContent = `${morph.perimeter.toLocaleString()} px`;
      scan._lastMorphometry = morph;
    }

    // Update Legend Panel
    const legendIntro = document.getElementById('legend-intro-text');
    const legendList = document.getElementById('legend-list');
    if (legendIntro) legendIntro.textContent = cfg.legendIntro;
    if (legendList) {
      legendList.innerHTML = cfg.legend
        .map(
          (item) => `
          <div class="legend-item">
            <div class="legend-swatch" style="background:${item.bg}; color:${item.color};">${item.swatch}</div>
            <div class="legend-item-body">
              <h4>${item.title}</h4>
              <p>${item.desc}</p>
            </div>
          </div>`
        )
        .join('');
    }
  }

  function exportCurrentOutputPng() {
    const scan = state.scans[state.activeIndex];
    const maskCanvas = document.getElementById('exam-mask-canvas');
    if (!scan || !maskCanvas) return;

    const safeName = scan.title.replace(/[^a-z0-9_-]/gi, '_').toLowerCase();
    const link = document.createElement('a');
    link.download = `oncofusion_${safeName}_${state.activeModel}.png`;
    link.href = maskCanvas.toDataURL('image/png');
    link.click();
  }

  function exportClinicalReportJson() {
    const scan = state.scans[state.activeIndex];
    if (!scan) return;

    const report = {
      generated_at: new Date().toISOString(),
      suite: 'OncoFusion Multi-Modal Tumor Detection & Segmentation',
      scan_title: scan.title,
      modality: scan.modality,
      slice: scan.sliceLabel,
      dimensions: scan.dimensions,
      ground_truth_matched: scan.hasRealGt,
      ground_truth_source: scan.gtSource,
      active_architecture: MODEL_CONFIG[state.activeModel].archName,
      lesion_morphometry: scan._lastMorphometry || null,
      model_evaluations: scan.backendData
        ? {
            normal_cnn: scan.backendData.models?.normal?.evaluation_study || null,
            segmentation_unetplusplus:
              scan.backendData.models?.segmentation?.evaluation_study || null,
            patching_adaptive_pdc:
              scan.backendData.models?.patching?.evaluation_study || null,
          }
        : 'Offline Otsu Fallback Mode',
    };

    const blob = new Blob([JSON.stringify(report, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const safeName = scan.title.replace(/[^a-z0-9_-]/gi, '_').toLowerCase();
    const link = document.createElement('a');
    link.download = `oncofusion_report_${safeName}.json`;
    link.href = url;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function initExaminePage() {
    loadSessionState();
    checkBackendStatus().then(() => renderExamineWorkspace());
    renderExamineWorkspace();

    document.addEventListener('click', (e) => {
      const modelBtn = e.target.closest('[data-model], [data-switch-model]');
      if (modelBtn) {
        const chosen =
          modelBtn.getAttribute('data-model') || modelBtn.getAttribute('data-switch-model');
        if (chosen && MODEL_CONFIG[chosen]) {
          state.activeModel = chosen;
          renderExamineWorkspace();
        }
        return;
      }

      const scanTab = e.target.closest('[data-exam-scan-idx]');
      if (scanTab) {
        const idx = parseInt(scanTab.getAttribute('data-exam-scan-idx') || '0', 10);
        if (Number.isFinite(idx) && state.scans[idx]) {
          state.activeIndex = idx;
          saveSessionState();
          renderExamineWorkspace();
        }
      }
    });

    const bboxBtn = document.getElementById('btn-toggle-bbox');
    if (bboxBtn) {
      bboxBtn.addEventListener('click', () => {
        state.showBBoxOverlay = !state.showBBoxOverlay;
        renderExamineWorkspace();
      });
    }

    const exportPngBtn = document.getElementById('btn-export-png');
    const exportReportBtn = document.getElementById('btn-export-report');
    if (exportPngBtn) exportPngBtn.addEventListener('click', exportCurrentOutputPng);
    if (exportReportBtn) exportReportBtn.addEventListener('click', exportClinicalReportJson);

    const maskStage = document.getElementById('exam-mask-stage');
    const pdcModal = document.getElementById('pdc-modal');
    const pdcModalImg = document.getElementById('pdc-modal-img');
    const closeModalBtn = document.getElementById('btn-close-pdc-modal');

    if (maskStage && pdcModal && pdcModalImg) {
      maskStage.addEventListener('click', () => {
        if (state.activeModel !== 'patch') return;
        const scan = state.scans[state.activeIndex];
        const gridUrl =
          scan?.backendData?._pdcGridUrl || scan?.backendData?.pdc_analysis?.fused?.image;
        if (gridUrl) {
          pdcModalImg.src = gridUrl;
          pdcModal.classList.remove('hidden-stage');
        }
      });
    }

    if (closeModalBtn && pdcModal) {
      closeModalBtn.addEventListener('click', () => pdcModal.classList.add('hidden-stage'));
      pdcModal.addEventListener('click', (e) => {
        if (e.target === pdcModal) pdcModal.classList.add('hidden-stage');
      });
      document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape') pdcModal.classList.add('hidden-stage');
      });
    }
  }

  // --------------------------------------------------------------------------
  // 8. BOOTSTRAP
  // --------------------------------------------------------------------------
  document.addEventListener('DOMContentLoaded', () => {
    initButtonRipples();
    initSmoothPageTransitions();

    const page = document.body.getAttribute('data-page');
    if (page === 'analysis') {
      initAnalysisPage();
    } else if (page === 'examine') {
      initExaminePage();
    }
  });
})();