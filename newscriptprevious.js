/**
 * OncoFusion Backend Integration Configuration
 * Connects directly to main.py (/api/v1/segment & /api/v1/status) without modifying main.py.
 * Automatically targets http://127.0.0.1:8000 when opened via Live Server or file://,
 * and uses relative paths when served directly by FastAPI on port 8000.
 */
window.ONCOFUSION_CONFIG = {
  apiBaseUrl: (window.location.port === '8000' && window.location.protocol.startsWith('http'))
    ? ''
    : 'http://127.0.0.1:8000',
  endpoints: {
    status: '/api/v1/status',
    segment: '/api/v1/segment'
  }
};

document.addEventListener('DOMContentLoaded', () => {
  const DB_NAME = 'OncoFusionScanDB';
  const STORE_NAME = 'scans';
  const CACHE_KEY = 'oncofusion_backend_result';

  // Same-tab smooth navigation
  document.querySelectorAll('a[href]').forEach(link => {
    const href = link.getAttribute('href');
    if (!href || href.startsWith('http') || href.startsWith('mailto:') || href.startsWith('#')) return;
    link.addEventListener('click', (e) => {
      e.preventDefault();
      document.body.classList.add('page-exiting');
      setTimeout(() => {
        window.location.href = href;
      }, 150);
    });
  });

  // Tactile Ripple on Buttons
  document.querySelectorAll('.nav-item, .btn-primary, .btn-secondary-outline, .model-switch-btn').forEach(el => {
    el.addEventListener('pointerdown', (e) => {
      const rect = el.getBoundingClientRect();
      const size = Math.max(rect.width, rect.height);
      const ripple = document.createElement('span');
      ripple.className = 'btn-ripple';
      ripple.style.width = `${size}px`;
      ripple.style.height = `${size}px`;
      ripple.style.left = `${e.clientX - rect.left - size / 2}px`;
      ripple.style.top = `${e.clientY - rect.top - size / 2}px`;
      el.appendChild(ripple);
      ripple.addEventListener('animationend', () => ripple.remove());
    });
  });

  // =========================================================
  // INDEXEDDB STORAGE (Stores parsed preview + raw File Blobs for main.py POST)
  // =========================================================
  function openScanDB() {
    return new Promise((resolve, reject) => {
      const req = indexedDB.open(DB_NAME, 2);
      req.onupgradeneeded = (e) => {
        const db = e.target.result;
        if (db.objectStoreNames.contains(STORE_NAME)) {
          db.deleteObjectStore(STORE_NAME);
        }
        db.createObjectStore(STORE_NAME, { keyPath: 'id' });
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error);
    });
  }

  async function saveParsedScans(scanRecords) {
    sessionStorage.removeItem(CACHE_KEY);
    const db = await openScanDB();
    return new Promise((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, 'readwrite');
      const store = tx.objectStore(STORE_NAME);
      store.clear();
      scanRecords.forEach(item => store.put(item));
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
  }

  async function updateScanRecord(record) {
    sessionStorage.removeItem(CACHE_KEY);
    const db = await openScanDB();
    return new Promise((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, 'readwrite');
      tx.objectStore(STORE_NAME).put(record);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
  }

  async function loadParsedScans() {
    try {
      const db = await openScanDB();
      return await new Promise((resolve, reject) => {
        const tx = db.transaction(STORE_NAME, 'readonly');
        const store = tx.objectStore(STORE_NAME);
        const req = store.getAll();
        req.onsuccess = () => resolve(req.result || []);
        req.onerror = () => reject(req.error);
      });
    } catch (_) {
      return [];
    }
  }

  // =========================================================
  // OTSU THRESHOLDING + 3x3 MORPHOLOGICAL BINARY MASK ENGINE
  // =========================================================
  function computeOtsuThreshold(normPixels) {
    const hist = new Uint32Array(256);
    let nonZeroCount = 0;

    for (let i = 0; i < normPixels.length; i++) {
      const v = normPixels[i];
      if (v > 5) {
        hist[v]++;
        nonZeroCount++;
      }
    }

    if (nonZeroCount === 0) return 140;

    let sum = 0;
    for (let t = 6; t < 256; t++) sum += t * hist[t];

    let sumB = 0;
    let wB = 0;
    let maxVar = -1;
    let bestThreshold = 140;

    for (let t = 6; t < 256; t++) {
      wB += hist[t];
      if (wB === 0) continue;
      const wF = nonZeroCount - wB;
      if (wF === 0) break;

      sumB += t * hist[t];
      const mB = sumB / wB;
      const mF = (sum - sumB) / wF;
      const betweenVar = wB * wF * (mB - mF) * (mB - mF);

      if (betweenVar > maxVar) {
        maxVar = betweenVar;
        bestThreshold = t;
      }
    }

    return Math.min(235, Math.max(25, Math.round(bestThreshold * 1.08)));
  }

  function buildBinaryMaskDataUrl(normPixels, width, height, threshold) {
    const total = width * height;
    const rawMask = new Uint8Array(total);
    for (let i = 0; i < total; i++) {
      rawMask[i] = normPixels[i] >= threshold ? 1 : 0;
    }

    const cleanMask = new Uint8Array(total);
    for (let y = 1; y < height - 1; y++) {
      for (let x = 1; x < width - 1; x++) {
        let count = 0;
        for (let dy = -1; dy <= 1; dy++) {
          for (let dx = -1; dx <= 1; dx++) {
            count += rawMask[(y + dy) * width + (x + dx)];
          }
        }
        cleanMask[y * width + x] = count >= 5 ? 1 : 0;
      }
    }

    const maskCanvas = document.createElement('canvas');
    maskCanvas.width = width;
    maskCanvas.height = height;
    const maskCtx = maskCanvas.getContext('2d');
    const maskData = maskCtx.createImageData(width, height);

    for (let i = 0; i < total; i++) {
      const idx = i * 4;
      const isRoi = cleanMask[i] === 1;
      maskData.data[idx] = isRoi ? 255 : 5;
      maskData.data[idx + 1] = isRoi ? 255 : 9;
      maskData.data[idx + 2] = isRoi ? 255 : 17;
      maskData.data[idx + 3] = 255;
    }

    maskCtx.putImageData(maskData, 0, 0);
    return maskCanvas.toDataURL('image/png');
  }

  // =========================================================
  // PURE FRONTEND BINARY PARSER FOR .DCM & .NII / .NII.GZ
  // =========================================================
  async function decompressIfGzip(buffer, fileName) {
    const u8 = new Uint8Array(buffer);
    const isGzipMagic = u8.length >= 2 && u8[0] === 0x1f && u8[1] === 0x8b;
    if (!isGzipMagic && !fileName.toLowerCase().endsWith('.gz')) {
      return buffer;
    }
    if (typeof DecompressionStream === 'undefined') {
      throw new Error('Browser does not support native gzip decompression.');
    }
    const ds = new DecompressionStream('gzip');
    const stream = new Response(new Blob([buffer]).stream().pipeThrough(ds));
    return await stream.arrayBuffer();
  }

  function renderGrayscaleAndMask(pixels, width, height) {
    const total = width * height;
    const canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext('2d');
    const imgData = ctx.createImageData(width, height);

    let min = Infinity;
    let max = -Infinity;
    for (let i = 0; i < total; i++) {
      const v = pixels[i];
      if (Number.isFinite(v)) {
        if (v < min) min = v;
        if (v > max) max = v;
      }
    }
    const range = max - min || 1;
    const normPixels = new Uint8Array(total);

    for (let i = 0; i < total; i++) {
      const norm = Math.max(0, Math.min(255, Math.round(((pixels[i] - min) / range) * 255)));
      normPixels[i] = norm;
      const idx = i * 4;
      imgData.data[idx] = norm;
      imgData.data[idx + 1] = norm;
      imgData.data[idx + 2] = norm;
      imgData.data[idx + 3] = 255;
    }

    ctx.putImageData(imgData, 0, 0);
    const otsuThreshold = computeOtsuThreshold(normPixels);
    const binaryMaskUrl = buildBinaryMaskDataUrl(normPixels, width, height, otsuThreshold);

    return {
      parsedImageUrl: canvas.toDataURL('image/png'),
      binaryMaskUrl,
      normPixels,
      otsuThreshold,
      width,
      height
    };
  }

  function parseNiftiBuffer(buffer) {
    const view = new DataView(buffer);
    let littleEndian = true;
    let sizeofHdr = view.getInt32(0, true);
    if (sizeofHdr !== 348 && sizeofHdr !== 540) {
      littleEndian = false;
      sizeofHdr = view.getInt32(0, false);
    }

    const isNifti2 = sizeofHdr === 540;
    let nx, ny, nz, datatype, voxOffset;

    if (!isNifti2) {
      nx = view.getInt16(42, littleEndian) || 256;
      ny = view.getInt16(44, littleEndian) || 256;
      nz = Math.max(1, view.getInt16(46, littleEndian));
      datatype = view.getInt16(70, littleEndian);
      voxOffset = Math.max(352, Math.floor(view.getFloat32(108, littleEndian)));
    } else {
      nx = Number(view.getBigInt64(16, littleEndian)) || 256;
      ny = Number(view.getBigInt64(24, littleEndian)) || 256;
      nz = Math.max(1, Number(view.getBigInt64(32, littleEndian)));
      datatype = view.getInt16(12, littleEndian);
      voxOffset = Math.max(544, Number(view.getBigInt64(168, littleEndian)));
    }

    const slicePixels = nx * ny;
    const midSlice = Math.floor(nz / 2);
    const bytesPerVoxelMap = { 2: 1, 4: 2, 8: 4, 16: 4, 64: 8, 256: 1, 512: 2, 768: 4 };
    const bpv = bytesPerVoxelMap[datatype] || 2;
    const byteStart = voxOffset + midSlice * slicePixels * bpv;

    const pixels = new Float32Array(slicePixels);
    for (let i = 0; i < slicePixels; i++) {
      const offset = byteStart + i * bpv;
      if (offset + bpv > buffer.byteLength) break;
      switch (datatype) {
        case 2:   pixels[i] = view.getUint8(offset); break;
        case 256: pixels[i] = view.getInt8(offset); break;
        case 4:   pixels[i] = view.getInt16(offset, littleEndian); break;
        case 512: pixels[i] = view.getUint16(offset, littleEndian); break;
        case 8:   pixels[i] = view.getInt32(offset, littleEndian); break;
        case 768: pixels[i] = view.getUint32(offset, littleEndian); break;
        case 16:  pixels[i] = view.getFloat32(offset, littleEndian); break;
        case 64:  pixels[i] = view.getFloat64(offset, littleEndian); break;
        default:  pixels[i] = view.getUint16(offset, littleEndian);
      }
    }

    return renderGrayscaleAndMask(pixels, nx, ny);
  }

  function parseDicomBuffer(buffer) {
    const view = new DataView(buffer);
    const bytes = new Uint8Array(buffer);
    let rows = 0;
    let cols = 0;
    let bitsAllocated = 16;
    let pixelRepresentation = 0;
    let pixelDataOffset = -1;

    for (let i = 0; i < bytes.length - 12; i++) {
      const group = view.getUint16(i, true);
      const elem = view.getUint16(i + 2, true);

      if (group === 0x0028 && elem === 0x0010) {
        rows = view.getUint16(i + 8, true);
      } else if (group === 0x0028 && elem === 0x0011) {
        cols = view.getUint16(i + 8, true);
      } else if (group === 0x0028 && elem === 0x0100) {
        bitsAllocated = view.getUint16(i + 8, true);
      } else if (group === 0x0028 && elem === 0x0103) {
        pixelRepresentation = view.getUint16(i + 8, true);
      } else if (group === 0x7fe0 && elem === 0x0010) {
        const vr0 = bytes[i + 4];
        const vr1 = bytes[i + 5];
        const isExplicit = (vr0 === 0x4f && (vr1 === 0x42 || vr1 === 0x57));
        pixelDataOffset = isExplicit ? i + 12 : i + 8;
        break;
      }
    }

    if (!rows || !cols || pixelDataOffset < 0) {
      const fallbackDim = 256;
      const total = fallbackDim * fallbackDim;
      const start = Math.max(0, buffer.byteLength - total * 2);
      const pixels = new Float32Array(total);
      for (let i = 0; i < total && start + i * 2 + 1 < buffer.byteLength; i++) {
        pixels[i] = view.getUint16(start + i * 2, true);
      }
      return renderGrayscaleAndMask(pixels, fallbackDim, fallbackDim);
    }

    const totalPixels = rows * cols;
    const pixels = new Float32Array(totalPixels);
    const is8Bit = bitsAllocated <= 8;

    for (let i = 0; i < totalPixels; i++) {
      const offset = pixelDataOffset + (is8Bit ? i : i * 2);
      if (offset + (is8Bit ? 1 : 2) > buffer.byteLength) break;
      if (is8Bit) {
        pixels[i] = view.getUint8(offset);
      } else {
        pixels[i] = pixelRepresentation === 1
          ? view.getInt16(offset, true)
          : view.getUint16(offset, true);
      }
    }

    return renderGrayscaleAndMask(pixels, cols, rows);
  }

  function detectBrainModalityTag(fileName) {
    const lower = fileName.toLowerCase();
    if (lower.includes('flair')) return 'FLAIR';
    if (lower.includes('t1ce') || lower.includes('t1c') || lower.includes('t1gd')) return 'T1ce';
    if (lower.includes('t2')) return 'T2';
    if (lower.includes('t1')) return 'T1';
    return 'T1';
  }

  async function parseMedicalFile(file, index) {
    const rawBuffer = await file.arrayBuffer();
    const buffer = await decompressIfGzip(rawBuffer, file.name);
    const lower = file.name.toLowerCase();
    const isNifti = lower.endsWith('.nii') || lower.endsWith('.nii.gz');
    const detectedSeq = isNifti ? detectBrainModalityTag(file.name) : null;

    const rendered = isNifti ? parseNiftiBuffer(buffer) : parseDicomBuffer(buffer);
    return {
      id: `scan_${Date.now()}_${index}`,
      fileName: file.name,
      fileBlob: file,
      scanType: isNifti ? 'brain' : 'breast',
      mriSequence: detectedSeq,
      modality: isNifti ? `Brain Tumor (MRI - ${detectedSeq})` : 'Breast Tumor (Mammogram - DICOM)',
      ext: lower.endsWith('.nii.gz') ? '.NII.GZ' : `.${file.name.split('.').pop().toUpperCase()}`,
      parsedImageUrl: rendered.parsedImageUrl,
      binaryMaskUrl: rendered.binaryMaskUrl,
      normPixels: rendered.normPixels,
      otsuThreshold: rendered.otsuThreshold,
      width: rendered.width,
      height: rendered.height
    };
  }

  // =========================================================
  // HOME PAGE (index.html): Upload + Single-MRI T1/T2/FLAIR Wait
  // =========================================================
  const dropzone = document.getElementById('dropzone');
  const fileInput = document.getElementById('dicom-input');
  const fileStatus = document.getElementById('file-status-text');
  const mriSequencePanel = document.getElementById('mri-sequence-panel');
  const mriSeqFilename = document.getElementById('mri-seq-filename');
  const continueParsedBtn = document.getElementById('continue-parsed-btn');
  const queueBox = document.getElementById('uploaded-queue-box');
  const queueCountBadge = document.getElementById('queue-count-badge');
  const queueList = document.getElementById('uploaded-queue-list');

  if (dropzone) {
    ['dragenter', 'dragover'].forEach(evt => {
      dropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        dropzone.classList.add('drag-active');
      });
    });

    ['dragleave', 'drop'].forEach(evt => {
      dropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        dropzone.classList.remove('drag-active');
      });
    });

    dropzone.addEventListener('drop', (e) => {
      if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
        handleMultipleFiles(Array.from(e.dataTransfer.files));
      }
    });
  }

  if (fileInput) {
    fileInput.addEventListener('change', (e) => {
      if (e.target.files && e.target.files.length > 0) {
        handleMultipleFiles(Array.from(e.target.files));
      }
    });
  }

  async function handleMultipleFiles(files) {
    fileStatus.textContent = `Parsing ${files.length} scan file(s)...`;
    fileStatus.style.color = '#34d399';
    if (mriSequencePanel) mriSequencePanel.classList.add('hidden-stage');
    if (queueBox) queueBox.classList.add('hidden-stage');

    try {
      const parsedRecords = [];
      for (let i = 0; i < files.length; i++) {
        const record = await parseMedicalFile(files[i], i);
        parsedRecords.push(record);
      }

      await saveParsedScans(parsedRecords);
      sessionStorage.setItem('oncofusion_active_index', '0');

      // IF SINGLE BRAIN MRI UPLOADED: Wait on Home page and show T1, T2, FLAIR selector
      if (parsedRecords.length === 1 && parsedRecords[0].scanType === 'brain') {
        const singleScan = parsedRecords[0];
        fileStatus.textContent = `Parsed: ${singleScan.fileName}`;
        if (mriSeqFilename) {
          mriSeqFilename.textContent = `Select sequence for ${singleScan.fileName}`;
        }
        if (mriSequencePanel) {
          mriSequencePanel.classList.remove('hidden-stage');
        }

        const seqPills = document.querySelectorAll('.seq-pill');
        seqPills.forEach(pill => {
          pill.classList.toggle('selected', pill.dataset.seq === (singleScan.mriSequence || 'T1'));
          pill.onclick = async () => {
            seqPills.forEach(p => p.classList.remove('selected'));
            pill.classList.add('selected');
            const chosenSeq = pill.dataset.seq;
            singleScan.mriSequence = chosenSeq;
            singleScan.modality = `Brain Tumor (MRI - ${chosenSeq})`;
            await updateScanRecord(singleScan);
          };
        });

        if (continueParsedBtn) {
          continueParsedBtn.onclick = () => {
            window.location.href = 'analysis.html';
          };
        }
        return;
      }

      if (queueBox && queueList && queueCountBadge) {
        queueCountBadge.textContent = `${parsedRecords.length} File${parsedRecords.length > 1 ? 's' : ''} Parsed`;
        queueList.innerHTML = parsedRecords
          .map(r => `<span class="queue-chip">${r.fileName}</span>`)
          .join('');
        queueBox.classList.remove('hidden-stage');
      }

      fileStatus.textContent = `Parsed ${parsedRecords.length} file(s) — Opening Parsed Scan...`;
      setTimeout(() => {
        window.location.href = 'analysis.html';
      }, 650);
    } catch (err) {
      fileStatus.textContent = `Parse error: ${err.message}`;
      fileStatus.style.color = '#fb7185';
    }
  }

  // =========================================================
  // BACKEND API CONNECTOR (Calls main.py /api/v1/segment directly)
  // =========================================================
  async function checkBackendStatus() {
    const cfg = window.ONCOFUSION_CONFIG || {};
    try {
      const res = await fetch(`${cfg.apiBaseUrl}${cfg.endpoints.status}`);
      if (!res.ok) return null;
      return await res.json();
    } catch (_) {
      return null;
    }
  }

  async function runBackendSegmentation(scans, activeIndex, forceRefresh = false) {
    const cfg = window.ONCOFUSION_CONFIG || {};
    const segmentUrl = `${cfg.apiBaseUrl}${cfg.endpoints.segment}?include_pdc=true`;
    const activeScan = scans[activeIndex];

    const cacheId = scans.map(s => `${s.fileName}_${s.mriSequence || ''}`).join('|') + `::${activeIndex}`;
    if (!forceRefresh) {
      try {
        const cachedRaw = sessionStorage.getItem(CACHE_KEY);
        if (cachedRaw) {
          const parsedCache = JSON.parse(cachedRaw);
          if (parsedCache.cacheId === cacheId && parsedCache.payload) {
            return { available: true, data: parsedCache.payload };
          }
        }
      } catch (_) {}
    }

    const formData = new FormData();

    if (activeScan.scanType === 'breast') {
      if (!activeScan.fileBlob) {
        return {
          available: false,
          message: 'Original DICOM file binary not available. Re-upload the .dcm file on Home.'
        };
      }
      formData.append('file', activeScan.fileBlob, activeScan.fileName);
    } else {
      // Brain MRI: main.py /api/v1/segment expects flair, t1ce, and t2 NIfTI files
      const brainScans = scans.filter(s => s.scanType === 'brain' && s.fileBlob);
      let flairScan = brainScans.find(s => s.mriSequence === 'FLAIR' || s.fileName.toLowerCase().includes('flair'));
      let t1ceScan = brainScans.find(s => s.mriSequence === 'T1ce' || s.mriSequence === 'T1' || s.fileName.toLowerCase().includes('t1'));
      let t2Scan = brainScans.find(s => s.mriSequence === 'T2' || s.fileName.toLowerCase().includes('t2'));

      if (brainScans.length >= 3 && (!flairScan || !t1ceScan || !t2Scan || flairScan === t1ceScan || t1ceScan === t2Scan)) {
        flairScan = brainScans[0];
        t1ceScan = brainScans[1];
        t2Scan = brainScans[2];
      }

      if (!flairScan || !t1ceScan || !t2Scan) {
        return {
          available: false,
          message: 'Brain model inference in main.py requires 3 NIfTI files (FLAIR, T1ce/T1, and T2). Upload all 3 .nii/.nii.gz files on Home.'
        };
      }

      formData.append('flair', flairScan.fileBlob, flairScan.fileName);
      formData.append('t1ce', t1ceScan.fileBlob, t1ceScan.fileName);
      formData.append('t2', t2Scan.fileBlob, t2Scan.fileName);
    }

    try {
      const controller = new AbortController();
      const timeoutId = setTimeout(() => controller.abort(), 90000);
      const res = await fetch(segmentUrl, {
        method: 'POST',
        body: formData,
        signal: controller.signal
      });
      clearTimeout(timeoutId);

      let data = null;
      try {
        data = await res.json();
      } catch (_) {}

      if (!res.ok || !data || !data.success) {
        const detailMsg = (data && (data.detail || data.message))
          ? (typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail))
          : `Backend error (${res.status}). Check FastAPI terminal logs.`;
        return {
          available: false,
          message: detailMsg
        };
      }

      try {
        sessionStorage.setItem(CACHE_KEY, JSON.stringify({ cacheId, payload: data }));
      } catch (_) {}

      return { available: true, data };
    } catch (_) {
      return {
        available: false,
        message: 'Cannot reach FastAPI backend at http://127.0.0.1:8000. Start main.py with uvicorn first.'
      };
    }
  }

  // =========================================================
  // CANVAS RENDERERS (Binary Mask + PDC Dilated Sampling Grid)
  // =========================================================
  function drawMaskOrOverlay(canvas, scanRecord, mode = 'mask') {
    if (!canvas || !scanRecord) return;
    const ctx = canvas.getContext('2d');
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    const baseImg = new Image();
    const maskImg = new Image();

    baseImg.onload = () => {
      maskImg.onload = () => {
        if (mode === 'mask') {
          ctx.drawImage(maskImg, 0, 0, w, h);
        } else {
          ctx.drawImage(baseImg, 0, 0, w, h);
          ctx.save();
          ctx.globalAlpha = 0.45;
          ctx.globalCompositeOperation = 'screen';
          ctx.drawImage(maskImg, 0, 0, w, h);
          ctx.restore();
        }
      };
      maskImg.src = scanRecord.binaryMaskUrl;
    };
    baseImg.src = scanRecord.parsedImageUrl;
  }

  function drawDataUrlToCanvas(canvas, dataUrl) {
    if (!canvas || !dataUrl) return;
    const ctx = canvas.getContext('2d');
    const img = new Image();
    img.onload = () => {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
    };
    img.src = dataUrl;
  }

  /**
   * Renders the 3-panel PDC Dilated Convolution Sampling map
   * (Dilation rate = 1, 2, 3 | kernel = 3x3) from `backendData.convolution_analysis.branch3`
   * returned by `capture_pdc_convolution_inputs` in main.py.
   */
  function drawPdcDilatedSamplingCanvas(canvas, backendData) {
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    const W = canvas.width;
    const H = canvas.height;

    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, W, H);

    ctx.fillStyle = '#0f172a';
    ctx.font = '700 11px Inter, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('Actual PDC Input Feature Map - Dilated Convolution Sampling', W / 2, 16);

    const branch3Panels = backendData?.convolution_analysis?.branch3;
    const padX = 8;
    const gap = 8;
    const topOffset = 42;
    const panelSize = Math.floor((W - padX * 2 - gap * 2) / 3);

    for (let idx = 0; idx < 3; idx++) {
      const rate = idx + 1;
      const x0 = padX + idx * (panelSize + gap);
      ctx.fillStyle = '#0f172a';
      ctx.font = '700 9px Inter, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('Dilated convolution', x0 + panelSize / 2, 28);
      ctx.fillText(`rate = ${rate}, kernel = 3`, x0 + panelSize / 2, 38);
    }

    if (Array.isArray(branch3Panels) && branch3Panels.length >= 3) {
      branch3Panels.slice(0, 3).forEach((panel, idx) => {
        const x0 = padX + idx * (panelSize + gap);
        const img = new Image();
        img.onload = () => {
          ctx.drawImage(img, x0, topOffset, panelSize, panelSize);
        };
        img.src = panel.grayscale_image;
      });
      return;
    }

    // If PDC model checkpoint was not loaded in main.py, display clear status inside canvas
    ctx.fillStyle = '#64748b';
    ctx.font = '600 11px Inter, sans-serif';
    ctx.fillText('PDC feature map unavailable (check PDC checkpoint in main.py)', W / 2, H / 2 + 12);
  }

  // =========================================================
  // METRIC FORMATTERS (Strictly real backend values — no dummies)
  // =========================================================
  function formatPct(val) {
    if (typeof val !== 'number' || Number.isNaN(val)) return 'N/A';
    return `${(val * 100).toFixed(1)}%`;
  }

  function formatDec(val) {
    if (typeof val !== 'number' || Number.isNaN(val)) return 'N/A';
    return val.toFixed(3);
  }

  function formatCount(val) {
    if (typeof val !== 'number' || Number.isNaN(val)) return '--';
    return val.toLocaleString();
  }

  // =========================================================
  // PAGE 2: PARSED SCAN & BINARY MASK PAGE (analysis.html)
  // =========================================================
  async function initParsedScanPage() {
    if (document.body.dataset.page !== 'analysis') return;

    const scans = await loadParsedScans();
    const errorCard = document.getElementById('no-files-error');
    const analysisMain = document.getElementById('analysis-main-content');

    if (!scans || scans.length === 0) {
      errorCard?.classList.remove('hidden-stage');
      analysisMain?.classList.add('hidden-stage');
      return;
    }

    errorCard?.classList.add('hidden-stage');
    analysisMain?.classList.remove('hidden-stage');

    let activeIndex = Math.min(
      scans.length - 1,
      Math.max(0, parseInt(sessionStorage.getItem('oncofusion_active_index') || '0', 10))
    );
    let currentMaskMode = 'mask';

    const thresholdSlider = document.getElementById('mask-threshold-slider');
    const thresholdValueLabel = document.getElementById('threshold-value-label');
    const resetOtsuBtn = document.getElementById('reset-otsu-btn');

    function renderActiveScan() {
      const current = scans[activeIndex];
      document.getElementById('detected-modality').textContent = current.modality;
      document.getElementById('active-file-label').textContent = current.fileName;
      document.getElementById('slice-counter').textContent = `${activeIndex + 1} of ${scans.length}`;
      document.getElementById('preview-file-chip').textContent = current.ext;
      document.getElementById('left-dimensions-badge').textContent = `${current.width}×${current.height} px`;
      document.getElementById('parsed-scan-img').src = current.parsedImageUrl;

      if (thresholdSlider && thresholdValueLabel) {
        thresholdSlider.value = current.otsuThreshold || 140;
        thresholdValueLabel.textContent = `Auto (${thresholdSlider.value})`;
      }

      drawMaskOrOverlay(document.getElementById('binary-mask-canvas'), current, currentMaskMode);
    }

    if (thresholdSlider) {
      thresholdSlider.addEventListener('input', () => {
        const current = scans[activeIndex];
        const val = parseInt(thresholdSlider.value, 10);
        if (thresholdValueLabel) thresholdValueLabel.textContent = `${val} / 255`;
        if (current && current.normPixels) {
          current.binaryMaskUrl = buildBinaryMaskDataUrl(current.normPixels, current.width, current.height, val);
          drawMaskOrOverlay(document.getElementById('binary-mask-canvas'), current, currentMaskMode);
        }
      });
    }

    if (resetOtsuBtn) {
      resetOtsuBtn.addEventListener('click', () => {
        const current = scans[activeIndex];
        if (current && current.normPixels) {
          const autoVal = computeOtsuThreshold(current.normPixels);
          current.otsuThreshold = autoVal;
          current.binaryMaskUrl = buildBinaryMaskDataUrl(current.normPixels, current.width, current.height, autoVal);
          if (thresholdSlider) thresholdSlider.value = autoVal;
          if (thresholdValueLabel) thresholdValueLabel.textContent = `Auto (${autoVal})`;
          drawMaskOrOverlay(document.getElementById('binary-mask-canvas'), current, currentMaskMode);
        }
      });
    }

    const multiFileBar = document.getElementById('multi-file-bar');
    const multiFileTabs = document.getElementById('multi-file-tabs');
    if (scans.length > 1 && multiFileBar && multiFileTabs) {
      multiFileBar.classList.remove('hidden-stage');
      multiFileTabs.innerHTML = scans
        .map((s, idx) => `<button type="button" class="file-tab-pill ${idx === activeIndex ? 'active' : ''}" data-idx="${idx}">${s.fileName}</button>`)
        .join('');

      multiFileTabs.querySelectorAll('.file-tab-pill').forEach(btn => {
        btn.addEventListener('click', () => {
          activeIndex = parseInt(btn.dataset.idx, 10);
          sessionStorage.setItem('oncofusion_active_index', String(activeIndex));
          multiFileTabs.querySelectorAll('.file-tab-pill').forEach(b => b.classList.remove('active'));
          btn.classList.add('active');
          renderActiveScan();
        });
      });
    }

    document.querySelectorAll('.pill-btn[data-mask-mode]').forEach(btn => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('.pill-btn[data-mask-mode]').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        currentMaskMode = btn.dataset.maskMode;
        document.getElementById('right-pane-title').textContent =
          currentMaskMode === 'mask' ? 'Binary Mask (Otsu Auto)' : 'Mask Overlay';
        renderActiveScan();
      });
    });

    // RUN MODELS BUTTON: Explicitly invokes main.py /api/v1/segment on click, then opens models.html
    const runModelsBtn = document.getElementById('run-models-btn');
    const runModelsLabel = document.getElementById('run-models-label');
    const flickerStage = document.getElementById('flicker-stage');

    if (runModelsBtn) {
      runModelsBtn.addEventListener('click', async () => {
        runModelsBtn.disabled = true;
        if (runModelsLabel) runModelsLabel.textContent = 'Running Models on Backend...';
        if (flickerStage) {
          flickerStage.classList.remove('diagnostic-flicker');
          void flickerStage.offsetWidth;
          flickerStage.classList.add('diagnostic-flicker');
        }

        // Execute POST /api/v1/segment in main.py right on button press
        await runBackendSegmentation(scans, activeIndex, true);
        window.location.href = 'models.html';
      });
    }

    renderActiveScan();
  }

  // =========================================================
  // PAGE 3: UNIFIED MODEL ANALYSIS PAGE (models.html)
  // =========================================================
  const MODEL_META = {
    normal: {
      badge: 'NORMAL',
      heading: 'Normal Model Analysis',
      outputTitle: 'Basic CNN Output',
      outputTag: 'Baseline CNN',
      pill: 'Basic CNN',
      defaultSummary: 'Baseline encoder-decoder CNN prediction from main.py.'
    },
    segmentation: {
      badge: 'SEGMENT',
      heading: 'Segmentation Model Analysis',
      outputTitle: 'U-Net++ Segmentation Output',
      outputTag: 'UNet++ ResNet34',
      pill: 'Segmentation Model',
      defaultSummary: 'UNet++ ResNet34 segmentation mask and ground-truth evaluation metrics.'
    },
    patching: {
      badge: 'PATCHING',
      heading: 'Patching Model Analysis (PDC)',
      outputTitle: 'PDC Dilated Convolution Sampling',
      outputTag: 'Rates 1, 2, 3 (3x3)',
      pill: 'AdaptivePDC Model',
      defaultSummary: 'Actual PDC input feature map showing 3x3 dilated convolution sampling across dilation rates 1, 2, and 3.'
    }
  };

  async function initModelsPage() {
    if (document.body.dataset.page !== 'models') return;

    const scans = await loadParsedScans();
    const errorCard = document.getElementById('no-files-error');
    const modelsMain = document.getElementById('models-main-content');

    if (!scans || scans.length === 0) {
      errorCard?.classList.remove('hidden-stage');
      modelsMain?.classList.add('hidden-stage');
      return;
    }

    errorCard?.classList.add('hidden-stage');
    modelsMain?.classList.remove('hidden-stage');

    const activeIndex = Math.min(
      scans.length - 1,
      Math.max(0, parseInt(sessionStorage.getItem('oncofusion_active_index') || '0', 10))
    );
    const current = scans[activeIndex];

    document.getElementById('detected-modality').textContent = current.modality;
    document.getElementById('active-file-label').textContent = current.fileName;
    document.getElementById('preview-file-chip').textContent = current.ext;
    document.getElementById('model-input-img').src = current.parsedImageUrl;
    document.getElementById('active-model-summary').textContent = 'Querying main.py (/api/v1/segment)...';

    let backendResult = await runBackendSegmentation(scans, activeIndex, false);
    let backendData = backendResult.available ? backendResult.data : null;

    const offlineBanner = document.getElementById('model-offline-banner');
    const offlineText = document.getElementById('model-offline-text');

    function syncHeaderWithBackend() {
      if (!backendResult.available && offlineBanner && offlineText) {
        offlineText.textContent = backendResult.message;
        offlineBanner.classList.remove('hidden-stage');
      } else if (backendData) {
        offlineBanner?.classList.add('hidden-stage');
        document.getElementById('detected-modality').textContent = backendData.modality || current.modality;
        if (backendData.original_image) {
          document.getElementById('model-input-img').src = backendData.original_image;
        }
      }
    }

    syncHeaderWithBackend();

    function renderModelView(modelKey) {
      const meta = MODEL_META[modelKey] || MODEL_META.normal;
      const modelEntry = backendData?.models?.[modelKey] || null;
      const modelNote = backendData?.model_notes?.[modelKey] || null;
      const evalStudy = modelEntry?.evaluation_study || backendData?.evaluation_study || null;
      const metrics = evalStudy?.available ? evalStudy.metrics : null;
      const cm = evalStudy?.available ? evalStudy.confusion_counts : null;

      document.querySelectorAll('.model-switch-btn').forEach(b => {
        b.classList.toggle('active', b.dataset.switchModel === modelKey);
      });

      document.getElementById('active-model-badge').textContent = meta.badge;
      document.getElementById('active-model-heading').textContent = meta.heading;
      document.getElementById('model-output-title').textContent = meta.outputTitle;
      document.getElementById('model-output-tag').textContent = modelEntry?.label || meta.outputTag;
      document.getElementById('perf-model-pill').textContent = modelEntry?.label || meta.pill;
      document.getElementById('cm-model-tag').textContent = modelEntry?.label || meta.pill;

      if (!backendData) {
        document.getElementById('perf-model-status').textContent = 'Backend Disconnected';
        document.getElementById('active-model-summary').textContent = backendResult.message;
      } else if (modelNote) {
        document.getElementById('perf-model-status').textContent = 'Checkpoint Not Loaded';
        document.getElementById('active-model-summary').textContent = modelNote;
      } else if (evalStudy && !evalStudy.available) {
        document.getElementById('perf-model-status').textContent = `Area: ${modelEntry?.area ?? 0} px (No GT XML/Seg)`;
        document.getElementById('active-model-summary').textContent =
          `${meta.defaultSummary} (${evalStudy.reason || 'Ground truth annotation not matched.'})`;
      } else {
        document.getElementById('perf-model-status').textContent =
          `Area: ${modelEntry?.area ?? 0} px • Dice: ${metrics ? formatDec(metrics.dice) : 'N/A'}`;
        document.getElementById('active-model-summary').textContent =
          backendData.ground_truth_source
            ? `${meta.defaultSummary} Evaluated against ${backendData.ground_truth_source}.`
            : meta.defaultSummary;
      }

      document.getElementById('perf-accuracy').textContent = metrics ? formatPct(metrics.accuracy) : 'N/A';
      document.getElementById('perf-precision').textContent = metrics ? formatPct(metrics.precision) : 'N/A';
      document.getElementById('perf-recall').textContent = metrics ? formatPct(metrics.recall_sensitivity) : 'N/A';
      document.getElementById('perf-f1').textContent = metrics ? formatDec(metrics.dice) : 'N/A';

      document.getElementById('cm-tn').textContent = cm ? formatCount(cm.true_negative) : '--';
      document.getElementById('cm-fp').textContent = cm ? formatCount(cm.false_positive) : '--';
      document.getElementById('cm-fn').textContent = cm ? formatCount(cm.false_negative) : '--';
      document.getElementById('cm-tp').textContent = cm ? formatCount(cm.true_positive) : '--';

      const outCanvas = document.getElementById('model-output-canvas');
      if (modelKey === 'patching') {
        drawPdcDilatedSamplingCanvas(outCanvas, backendData);
      } else if (modelEntry?.mapped_image) {
        drawDataUrlToCanvas(outCanvas, modelEntry.mapped_image);
      } else if (backendData?.mapped_image) {
        drawDataUrlToCanvas(outCanvas, backendData.mapped_image);
      } else {
        drawMaskOrOverlay(outCanvas, current, 'overlay');
      }
    }

    // Clicking Normal, Segmentation, or Patching button calls main.py if needed & updates the view
    document.querySelectorAll('.model-switch-btn').forEach(btn => {
      btn.addEventListener('click', async () => {
        const selectedModel = btn.dataset.switchModel;
        if (!backendData) {
          document.getElementById('active-model-summary').textContent = 'Calling main.py (/api/v1/segment)...';
          backendResult = await runBackendSegmentation(scans, activeIndex, true);
          backendData = backendResult.available ? backendResult.data : null;
          syncHeaderWithBackend();
        }
        renderModelView(selectedModel);
      });
    });

    renderModelView('normal');
  }

  // =========================================================
  // PAGE 4: EXAMINE SIDE-BY-SIDE PAGE (examine.html)
  // =========================================================
  async function initExaminePage() {
    if (document.body.dataset.page !== 'examine') return;

    const scans = await loadParsedScans();
    const errorCard = document.getElementById('no-files-error');
    const examineMain = document.getElementById('examine-main-content');

    if (!scans || scans.length === 0) {
      errorCard?.classList.remove('hidden-stage');
      examineMain?.classList.add('hidden-stage');
      return;
    }

    errorCard?.classList.add('hidden-stage');
    examineMain?.classList.remove('hidden-stage');

    const activeIndex = Math.min(
      scans.length - 1,
      Math.max(0, parseInt(sessionStorage.getItem('oncofusion_active_index') || '0', 10))
    );
    const current = scans[activeIndex];

    document.getElementById('detected-modality').textContent = current.modality;
    document.getElementById('active-file-label').textContent = current.fileName;

    const backendResult = await runBackendSegmentation(scans, activeIndex, false);
    const backendData = backendResult.available ? backendResult.data : null;

    const offlineBanner = document.getElementById('model-offline-banner');
    const offlineText = document.getElementById('model-offline-text');
    if (!backendResult.available && offlineBanner && offlineText) {
      offlineText.textContent = backendResult.message;
      offlineBanner.classList.remove('hidden-stage');
    } else if (backendData?.modality) {
      document.getElementById('detected-modality').textContent = backendData.modality;
    }

    const columnMap = [
      { key: 'normal', canvasId: 'examine-normal-canvas' },
      { key: 'segmentation', canvasId: 'examine-seg-canvas' },
      { key: 'patching', canvasId: 'examine-patch-canvas' }
    ];

    columnMap.forEach(({ key, canvasId }) => {
      const canvas = document.getElementById(canvasId);
      const colBody = canvas?.closest('.examine-col-body');
      const modelEntry = backendData?.models?.[key] || null;
      const evalStudy = modelEntry?.evaluation_study || null;
      const metrics = evalStudy?.available ? evalStudy.metrics : null;
      const cm = evalStudy?.available ? evalStudy.confusion_counts : null;

      if (key === 'patching') {
        drawPdcDilatedSamplingCanvas(canvas, backendData);
      } else if (modelEntry?.mapped_image) {
        drawDataUrlToCanvas(canvas, modelEntry.mapped_image);
      } else {
        drawMaskOrOverlay(canvas, current, key === 'segmentation' ? 'mask' : 'overlay');
      }

      if (colBody) {
        const vals = colBody.querySelectorAll('.metric-val');
        if (vals.length >= 4) {
          vals[0].textContent = metrics ? formatPct(metrics.accuracy) : 'N/A';
          vals[1].textContent = metrics ? formatPct(metrics.precision) : 'N/A';
          vals[2].textContent = metrics ? formatPct(metrics.recall_sensitivity) : 'N/A';
          vals[3].textContent = metrics ? formatDec(metrics.dice) : 'N/A';
        }

        const tnEl = colBody.querySelector('.cm-cell.tn strong');
        const fpEl = colBody.querySelector('.cm-cell.fp strong');
        const fnEl = colBody.querySelector('.cm-cell.fn strong');
        const tpEl = colBody.querySelector('.cm-cell.tp strong');

        if (tnEl) tnEl.textContent = cm ? formatCount(cm.true_negative) : '--';
        if (fpEl) fpEl.textContent = cm ? formatCount(cm.false_positive) : '--';
        if (fnEl) fnEl.textContent = cm ? formatCount(cm.false_negative) : '--';
        if (tpEl) tpEl.textContent = cm ? formatCount(cm.true_positive) : '--';
      }
    });
  }

  initParsedScanPage();
  initModelsPage();
  initExaminePage();
});