document.addEventListener('DOMContentLoaded', () => {
  const STORAGE_KEY = 'oncofusion_scan_session';

  // Step 01 Elements (Present on index.html)
  const step1Card = document.getElementById('step-1');
  const dropzone = document.getElementById('dropzone');
  const fileInput = document.getElementById('dicom-input');
  const fileStatus = document.getElementById('file-status-text');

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
  let currentModalityLabel = 'Mammogram (DICOM)';
  let currentExtLabel = '.DCM / .NII';

  function saveSessionState() {
    try {
      localStorage.setItem(
        STORAGE_KEY,
        JSON.stringify({
          uploaded: fileUploaded,
          modality: currentModalityLabel,
          ext: currentExtLabel,
          primaryName: uploadedScans.primary ? uploadedScans.primary.name : '',
          t1Name: uploadedScans.t1 ? uploadedScans.t1.name : '',
          t2Name: uploadedScans.t2 ? uploadedScans.t2.name : '',
          flairName: uploadedScans.flair ? uploadedScans.flair.name : '',
          outputs: studyOutputs
        })
      );
    } catch (_) {}
  }

  // Hydrate results.html when opened in a new tab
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
      if (!fileUploaded) return;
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
    fileStatus.textContent = `Uploading: ${file.name}...`;
    fileStatus.style.color = '#38bdf8';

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
    }, 900);
  }

  // Run Segmentation Button -> Opens results.html in a new tab
  if (runBtn) {
    runBtn.addEventListener('click', () => {
      if (!fileUploaded) return;

      step2Card.classList.add('analyzing-active');
      bannerBox.classList.add('banner-animating');
      runBtn.classList.add('running');
      runBtnLabel.textContent = 'Segmenting Scan...';

      saveSessionState();

      setTimeout(() => {
        step2Card.classList.remove('analyzing-active');
        runBtn.classList.remove('running');
        runBtnLabel.textContent = 'Run Segmentation \u2192';

        window.open('results.html', '_blank', 'noopener,noreferrer');
      }, 1000);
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

  // Live sync if another tab uploads while results.html is already open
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