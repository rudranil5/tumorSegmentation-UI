document.addEventListener('DOMContentLoaded', () => {
  const STORAGE_KEY = 'oncofusion_scan_session';
  const CHANNEL_NAME = 'oncofusion_tab_sync';
  const syncChannel = typeof BroadcastChannel !== 'undefined' ? new BroadcastChannel(CHANNEL_NAME) : null;

  // Register this tab's unique window.name so other tabs can focus/reuse it
  const currentTabName = document.body.dataset.tabName || '';
  if (currentTabName && window.name !== currentTabName) {
    window.name = currentTabName;
  }

  // Tactile Optical Ripple for Interactive Controls
  function attachTactileRipple(selector) {
    document.querySelectorAll(selector).forEach(el => {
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
  }

  attachTactileRipple('.nav-item, .btn-primary, .modality-card, .study-card');

  // Open or switch to an existing named tab, and trigger a clean visual focus pulse
  function openOrFocusTab(url, targetTabName, triggerEl = null) {
    if (window.name === targetTabName) {
      window.scrollTo({ top: 0, behavior: 'smooth' });
      return;
    }

    if (triggerEl) {
      triggerEl.classList.add('is-launching');
      setTimeout(() => triggerEl.classList.remove('is-launching'), 450);
    }

    document.body.classList.add('nav-transitioning');
    setTimeout(() => document.body.classList.remove('nav-transitioning'), 280);

    const tabRef = window.open('', targetTabName);
    let alreadyOpen = false;

    try {
      alreadyOpen = Boolean(
        tabRef &&
        !tabRef.closed &&
        tabRef.location &&
        tabRef.location.href &&
        tabRef.location.href !== 'about:blank'
      );
    } catch (_) {
      alreadyOpen = false;
    }

    if (alreadyOpen) {
      tabRef.focus();
      if (syncChannel) {
        syncChannel.postMessage({ type: 'SYNC_AND_FOCUS', target: targetTabName });
      }
      if (typeof tabRef.hydrateResultsPage === 'function') {
        tabRef.hydrateResultsPage();
      }
      if (typeof tabRef.triggerTabFocusPulse === 'function') {
        tabRef.triggerTabFocusPulse();
      }
    } else {
      const opened = window.open(url, targetTabName);
      if (opened) opened.focus();
    }
  }

  window.triggerTabFocusPulse = function () {
    document.body.classList.remove('tab-refocused');
    void document.body.offsetWidth;
    document.body.classList.add('tab-refocused');
  };

  // Intercept all navigation links with data-tab-target
  document.querySelectorAll('a[data-tab-target]').forEach(link => {
    link.addEventListener('click', (e) => {
      e.preventDefault();
      const url = link.getAttribute('href');
      const targetTab = link.dataset.tabTarget;
      openOrFocusTab(url, targetTab, link);
    });
  });

  // Step 01 Elements (Present on index.html)
  const step1Card = document.getElementById('step-1');
  const dropzone = document.getElementById('dropzone');
  const fileInput = document.getElementById('dicom-input');
  const fileStatus = document.getElementById('file-status-text');

  // Inject clinical ingestion progress bar into dropzone dynamically (zero HTML edits needed)
  let uploadTelemetryBar = null;
  if (dropzone && fileStatus) {
    uploadTelemetryBar = document.createElement('div');
    uploadTelemetryBar.className = 'upload-telemetry-bar';
    uploadTelemetryBar.innerHTML = '<div class="upload-telemetry-fill"></div>';
    fileStatus.insertAdjacentElement('afterend', uploadTelemetryBar);
  }

  // Conditional 3-Sequence MRI Elements (T1, T2, FLAIR)
  const mriSeqWrapper = document.getElementById('mri-sequences-wrapper');
  const seqInputs = {
    t1: document.getElementById('input-t1'),
    t2: document.getElementById('input-t2'),
    flair: document.getElementById('input-flair')
  };

  // Step 02 Elements (Present on index.html)
  const step2Card = document.getElementById('step-2');
  const bannerBox = document.getElementById('banner-box');
  const bannerTitle = document.getElementById('banner-title');
  const selectionPrompt = document.getElementById('selection-prompt');
  const runBtnWrapper = document.getElementById('run-btn-wrapper');
  const runBtn = document.getElementById('run-btn');
  const runBtnLabel = document.getElementById('run-btn-label');
  const modalityCards = document.querySelectorAll('.modality-card');

  // Upgrade bannerBox structure & inject diagnostic telemetry bar + spinner dynamically
  let telemetryStageText = null;
  let telemetryPercentText = null;
  let telemetryProgressBar = null;

  if (bannerBox && bannerTitle) {
    const sparkle = bannerBox.querySelector('.sparkle-icon');
    const headerRow = document.createElement('div');
    headerRow.className = 'banner-header-row';
    if (sparkle) headerRow.appendChild(sparkle);
    headerRow.appendChild(bannerTitle);
    bannerBox.appendChild(headerRow);

    const telemetryBox = document.createElement('div');
    telemetryBox.className = 'pipeline-telemetry';
    telemetryBox.innerHTML = `
      <div class="telemetry-readout">
        <span id="telemetry-stage-label">Initializing inference pipeline...</span>
        <span id="telemetry-pct-label">0%</span>
      </div>
      <div class="telemetry-track">
        <div class="telemetry-progress" id="telemetry-progress-fill"></div>
      </div>
    `;
    bannerBox.appendChild(telemetryBox);

    telemetryStageText = document.getElementById('telemetry-stage-label');
    telemetryPercentText = document.getElementById('telemetry-pct-label');
    telemetryProgressBar = document.getElementById('telemetry-progress-fill');
  }

  if (runBtn && runBtnLabel) {
    const spinner = document.createElement('span');
    spinner.className = 'btn-spinner';
    runBtn.insertBefore(spinner, runBtnLabel);
  }

  // Status & Step 03 Elements (Present on results.html)
  const detectedText = document.getElementById('detected-modality');
  const statusCard = document.getElementById('status-card');
  const resultsEmptyNotice = document.getElementById('results-empty-notice');
  const step3Card = document.getElementById('step-3');
  const fileChip = document.getElementById('preview-file-chip');

  const topStudyCards = document.querySelectorAll('.study-card[data-sync-target]');
  const pillButtons = document.querySelectorAll('.pill-btn[data-target]');
  const leftPane = document.getElementById('left-preview-pane');
  const rightPane = document.getElementById('right-output-pane');

  const origPlaceholder = document.getElementById('original-placeholder');
  const origImg = document.getElementById('original-scan-img');

  const outPlaceholder = document.getElementById('output-placeholder');
  const outImg = document.getElementById('ai-output-img');
  const chartsView = document.getElementById('charts-view');
  const outputTitle = document.getElementById('output-pane-title');

  // State tracking for uploaded files
  const uploadedScans = {
    primary: null,
    t1: null,
    t2: null,
    flair: null
  };

  const studyOutputs = {
    original: '',
    segmented: '',
    masked: '',
    overlay: ''
  };

  let activeTab = 'segmented';
  let fileUploaded = false;
  let isSegmenting = false;
  let currentModalityLabel = 'Mammogram (DICOM)';
  let currentExtLabel = '.DCM / .NII';

  function saveSessionState() {
    const payload = {
      uploaded: fileUploaded,
      modality: currentModalityLabel,
      ext: currentExtLabel,
      primaryName: uploadedScans.primary ? uploadedScans.primary.name : '',
      t1Name: uploadedScans.t1 ? uploadedScans.t1.name : '',
      t2Name: uploadedScans.t2 ? uploadedScans.t2.name : '',
      flairName: uploadedScans.flair ? uploadedScans.flair.name : '',
      outputs: studyOutputs,
      updatedAt: Date.now()
    };

    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(payload));
    } catch (_) {}

    if (syncChannel) {
      syncChannel.postMessage({ type: 'STATE_UPDATED', payload });
    }
  }

  // Hydrate results.html whenever opened or updated from index.html
  function hydrateResultsPage() {
    if (!step3Card) return;
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (!raw) return;
      const state = JSON.parse(raw);
      if (!state || !state.uploaded) return;

      if (resultsEmptyNotice) resultsEmptyNotice.classList.add('hidden');
      if (detectedText && state.modality) detectedText.textContent = state.modality;
      if (fileChip && state.ext) fileChip.textContent = state.ext;

      if (statusCard) {
        statusCard.classList.remove('hidden-stage');
        statusCard.classList.add('reveal-stage');
      }
      step3Card.classList.remove('hidden-stage');
      step3Card.classList.add('reveal-stage');

      if (state.outputs) {
        Object.assign(studyOutputs, state.outputs);
        if (studyOutputs.original && origImg && origPlaceholder) {
          origImg.src = studyOutputs.original;
          origImg.classList.remove('hidden');
          origPlaceholder.classList.add('hidden');
        }
      }
      syncStudyView(activeTab);
    } catch (_) {}
  }

  window.hydrateResultsPage = hydrateResultsPage;

  // Helper: Select Modality & Update Banner Text
  function setModality(type) {
    modalityCards.forEach(card => {
      const isMatch = card.dataset.type === type;
      card.classList.toggle('selected', isMatch);
      if (isMatch) {
        currentModalityLabel = card.dataset.modality;
      }
    });

    if (bannerTitle) {
      bannerTitle.textContent =
        type === 'brain'
          ? 'Start the Brain Tumor Segmentation'
          : 'Start the Breast Tumor Segmentation';
    }

    saveSessionState();
  }

  // Manual click on Brain Tumor / Breast Tumor cards (only active after upload)
  modalityCards.forEach(card => {
    card.addEventListener('click', () => {
      if (!fileUploaded || isSegmenting) return;
      setModality(card.dataset.type);
    });
  });

  // Helper: Mark an individual T1/T2/FLAIR slot as uploaded
  function markSequenceUploaded(seqKey, file) {
    uploadedScans[seqKey] = file;
    const card = document.getElementById(`card-${seqKey}`);
    const check = document.getElementById(`check-${seqKey}`);
    const status = document.getElementById(`status-${seqKey}`);

    if (card) card.classList.add('uploaded');
    if (check) check.textContent = 'Ready';
    if (status) status.textContent = file.name;
    saveSessionState();
  }

  function resetSequences() {
    ['t1', 't2', 'flair'].forEach(key => {
      uploadedScans[key] = null;
      const card = document.getElementById(`card-${key}`);
      const check = document.getElementById(`check-${key}`);
      const status = document.getElementById(`status-${key}`);
      if (seqInputs[key]) seqInputs[key].value = '';
      if (card) card.classList.remove('uploaded');
      if (check) check.textContent = 'Required';
      if (status) status.textContent = `Click to upload ${key.toUpperCase()} (.nii)`;
    });
  }

  // Attach listeners for T1, T2, and FLAIR inputs
  Object.entries(seqInputs).forEach(([key, inputEl]) => {
    if (!inputEl) return;
    inputEl.addEventListener('change', (e) => {
      if (e.target.files.length > 0) {
        markSequenceUploaded(key, e.target.files[0]);
      }
    });
  });

  // Drag & Drop visual bounce feedback on main dropzone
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
        fileInput.files = e.dataTransfer.files;
        handleFileUpload(e.dataTransfer.files[0]);
      }
    });
  }

  // Primary File Input Change Handler
  if (fileInput) {
    fileInput.addEventListener('change', (e) => {
      if (e.target.files.length > 0) {
        handleFileUpload(e.target.files[0]);
      }
    });
  }

  function handleFileUpload(file) {
    fileUploaded = true;
    uploadedScans.primary = file;
    const lowerName = file.name.toLowerCase();
    const isNifti = lowerName.endsWith('.nii') || lowerName.endsWith('.nii.gz');

    step1Card.classList.add('is-uploading');
    fileStatus.textContent = `Ingesting header: ${file.name}...`;
    fileStatus.style.color = '#34d399';

    setTimeout(() => {
      step1Card.classList.remove('is-uploading');
      fileStatus.textContent = `Uploaded: ${file.name}`;
      fileStatus.style.color = '#10b981';

      currentExtLabel = lowerName.endsWith('.nii.gz')
        ? '.NII.GZ'
        : `.${file.name.split('.').pop().toUpperCase()}`;

      if (isNifti) {
        setModality('brain');
        resetSequences();

        if (lowerName.includes('flair')) {
          markSequenceUploaded('flair', file);
        } else if (lowerName.includes('t2')) {
          markSequenceUploaded('t2', file);
        } else {
          markSequenceUploaded('t1', file);
        }

        if (mriSeqWrapper) {
          mriSeqWrapper.classList.remove('hidden-stage');
          mriSeqWrapper.classList.add('reveal-stage');
        }
      } else {
        setModality('breast');
        resetSequences();
        if (mriSeqWrapper) {
          mriSeqWrapper.classList.add('hidden-stage');
          mriSeqWrapper.classList.remove('reveal-stage');
        }
      }

      if (selectionPrompt) {
        selectionPrompt.textContent = 'Select the appropriate segmentation type based on AI prediction.';
      }

      bannerBox.classList.remove('hidden-stage');
      bannerBox.classList.add('reveal-stage', 'banner-animating');

      runBtnWrapper.classList.remove('hidden-stage');
      runBtnWrapper.classList.add('reveal-stage');

      saveSessionState();
    }, 950);
  }

  // Run Segmentation Button -> Clinical Multi-Stage Telemetry Loader -> Focus/Open Results Tab
  if (runBtn) {
    runBtn.addEventListener('click', () => {
      if (!fileUploaded || isSegmenting) return;
      isSegmenting = true;

      step2Card.classList.add('analyzing-active');
      bannerBox.classList.add('banner-animating');
      runBtn.classList.add('running');
      runBtnLabel.textContent = 'Processing Scan...';

      const stages = [
        { pct: 28, text: 'Normalizing voxel intensity & slice spacing...' },
        { pct: 64, text: 'Executing multi-scale neural segmentation...' },
        { pct: 94, text: 'Computing ROI boundaries & confidence metrics...' },
        { pct: 100, text: 'Segmentation complete — dispatching study...' }
      ];

      let stepIdx = 0;
      const updateStage = () => {
        const current = stages[stepIdx];
        if (!current) return;
        if (telemetryStageText) telemetryStageText.textContent = current.text;
        if (telemetryPercentText) telemetryPercentText.textContent = `${current.pct}%`;
        if (telemetryProgressBar) telemetryProgressBar.style.width = `${current.pct}%`;
        stepIdx += 1;
      };

      updateStage();
      const stageTimer = setInterval(updateStage, 320);

      saveSessionState();

      setTimeout(() => {
        clearInterval(stageTimer);
        isSegmenting = false;
        step2Card.classList.remove('analyzing-active');
        runBtn.classList.remove('running');
        runBtnLabel.textContent = 'Run Segmentation \u2192';
        if (telemetryProgressBar) telemetryProgressBar.style.width = '0%';

        openOrFocusTab('results.html', 'oncofusion_results', runBtn);
      }, 1350);
    });
  }

  // Unified Step 03 Sync Controller (for results.html)
  const titles = {
    segmented: 'Segmented Output',
    masked: 'Binary Mask',
    overlay: 'Mapped Overlay',
    charts: 'Convolution Matrix & PDC'
  };

  function syncStudyView(target) {
    if (!rightPane || !leftPane) return;

    topStudyCards.forEach(card => {
      card.classList.toggle('active-study', card.dataset.syncTarget === target);
    });

    if (target === 'original') {
      leftPane.classList.add('pane-highlight');
      rightPane.classList.remove('pane-highlight');
      leftPane.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
      return;
    }

    leftPane.classList.remove('pane-highlight');
    rightPane.classList.add('pane-highlight');

    activeTab = target;
    if (outputTitle) outputTitle.textContent = titles[target] || 'Analysis Output';

    pillButtons.forEach(btn => {
      btn.classList.toggle('active', btn.dataset.target === target);
    });

    if (target === 'charts') {
      if (outPlaceholder) outPlaceholder.classList.add('hidden');
      if (outImg) outImg.classList.add('hidden');
      if (chartsView) chartsView.classList.remove('hidden');
      return;
    }

    if (chartsView) chartsView.classList.add('hidden');
    const imgSrc = studyOutputs[target];

    if (imgSrc && outImg && outPlaceholder) {
      outImg.src = imgSrc;
      outImg.classList.remove('hidden');
      outPlaceholder.classList.add('hidden');
    } else if (outImg && outPlaceholder) {
      outImg.classList.add('hidden');
      outPlaceholder.classList.remove('hidden');
    }
  }

  topStudyCards.forEach(card => {
    card.addEventListener('click', () => {
      syncStudyView(card.dataset.syncTarget);
    });
  });

  pillButtons.forEach(btn => {
    btn.addEventListener('click', () => {
      syncStudyView(btn.dataset.target);
    });
  });

  // Live cross-tab updates via BroadcastChannel and storage events
  if (syncChannel) {
    syncChannel.onmessage = (event) => {
      const msg = event.data;
      if (!msg) return;
      if (msg.type === 'STATE_UPDATED') {
        hydrateResultsPage();
      } else if (msg.type === 'SYNC_AND_FOCUS' && msg.target === window.name) {
        hydrateResultsPage();
        window.triggerTabFocusPulse();
        window.focus();
      }
    };
  }

  window.addEventListener('storage', (e) => {
    if (e.key === STORAGE_KEY) {
      hydrateResultsPage();
    }
  });

  // Expose uploaded files & output loader for backend API integration
  window.getUploadedScans = () => uploadedScans;

  window.loadStudyResults = function (data) {
    studyOutputs.original = data.originalUrl || '';
    studyOutputs.segmented = data.segmentedUrl || '';
    studyOutputs.masked = data.maskedUrl || '';
    studyOutputs.overlay = data.overlayUrl || '';
    saveSessionState();

    if (studyOutputs.original && origImg && origPlaceholder) {
      origImg.src = studyOutputs.original;
      origImg.classList.remove('hidden');
      origPlaceholder.classList.add('hidden');
    }

    syncStudyView(activeTab);
  };

  hydrateResultsPage();
});