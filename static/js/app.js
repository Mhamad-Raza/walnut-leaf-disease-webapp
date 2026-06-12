(function () {
  const $ = (selector) => document.querySelector(selector);
  const $$ = (selector) => document.querySelectorAll(selector);

  const form = $('#prediction-form');
  const imageInput = $('#image-input');
  const dropzone = $('#dropzone');
  const uploadPreviewWrap = $('#upload-preview-wrap');
  const uploadPreview = $('#upload-preview');
  const clearUpload = $('#clear-upload');
  const analyzeUpload = $('#analyze-upload');

  const video = $('#camera-video');
  const canvas = $('#capture-canvas');
  const cameraPreview = $('#camera-preview');
  const openCamera = $('#open-camera');
  const captureImage = $('#capture-image');
  const analyzeCamera = $('#analyze-camera');

  const emptyResult = $('#empty-result');
  const resultContent = $('#result-content');
  const loadingState = $('#loading-state');
  const errorMessage = $('#error-message');
  const resultImage = $('#result-image');
  const predictedClass = $('#predicted-class');
  const confidenceValue = $('#confidence-value');
  const confidenceProgress = $('#confidence-progress');
  const recommendationText = $('#recommendation-text');
  const uploadAnother = $('#upload-another');
  const downloadResult = $('#download-result');

  let selectedFile = null;
  let capturedBlob = null;
  let cameraStream = null;

  function show(el) { if (el) el.classList.remove('hidden'); }
  function hide(el) { if (el) el.classList.add('hidden'); }

  function resetResultError() {
    if (!errorMessage) return;
    hide(errorMessage);
    errorMessage.textContent = '';
  }

  function showError(message) {
    if (!errorMessage) return;
    errorMessage.textContent = message || 'An unexpected error occurred.';
    show(errorMessage);
    hide(loadingState);
  }

  function setLoading(isLoading) {
    if (isLoading) {
      hide(emptyResult);
      hide(resultContent);
      resetResultError();
      show(loadingState);
    } else {
      hide(loadingState);
    }
  }

  function validImage(file) {
    const allowedTypes = ['image/jpeg', 'image/png', 'image/jpg'];
    if (!file) return false;
    if (!allowedTypes.includes(file.type)) {
      showError('Invalid file type. Please upload a JPG, JPEG, or PNG image.');
      return false;
    }
    if (file.size > 10 * 1024 * 1024) {
      showError('Image is too large. Maximum upload size is 10MB.');
      return false;
    }
    return true;
  }

  function setUploadPreview(file) {
    if (!validImage(file)) return;
    selectedFile = file;
    const reader = new FileReader();
    reader.onload = (event) => {
      uploadPreview.src = event.target.result;
      show(uploadPreviewWrap);
      analyzeUpload.disabled = false;
    };
    reader.readAsDataURL(file);
  }

  async function sendForPrediction(file) {
    const data = new FormData();
    data.append('image', file, file.name || 'camera_capture.jpg');
    setLoading(true);

    try {
      const response = await fetch('/predict', {
        method: 'POST',
        body: data,
      });
      const result = await response.json();
      setLoading(false);

      if (!result.success) {
        showError(result.error || 'Prediction failed.');
        if (result.image_url) {
          resultImage.src = result.image_url;
        }
        show(emptyResult);
        return;
      }

      updateResult(result);
    } catch (error) {
      setLoading(false);
      showError('Could not connect to the prediction API. Please check the server.');
    }
  }

  function updateResult(result) {
    hide(emptyResult);
    resetResultError();
    show(resultContent);
    resultImage.src = result.image_url;
    predictedClass.textContent = result.predicted_class;
    confidenceValue.textContent = `${Number(result.confidence).toFixed(1)}%`;
    confidenceProgress.style.width = `${Math.min(Number(result.confidence), 100)}%`;
    recommendationText.textContent = result.recommendation;
    downloadResult.href = `/download-result/${result.history_id}`;
    downloadResult.classList.remove('disabled');
    downloadResult.setAttribute('aria-disabled', 'false');
  }

  function resetUploadState() {
    selectedFile = null;
    capturedBlob = null;
    if (imageInput) imageInput.value = '';
    if (uploadPreview) uploadPreview.removeAttribute('src');
    hide(uploadPreviewWrap);
    if (cameraPreview) {
      cameraPreview.removeAttribute('src');
      hide(cameraPreview);
    }
    if (video) show(video);
    if (analyzeUpload) analyzeUpload.disabled = true;
    if (analyzeCamera) analyzeCamera.disabled = true;
    if (downloadResult) {
      downloadResult.href = '#';
      downloadResult.classList.add('disabled');
      downloadResult.setAttribute('aria-disabled', 'true');
    }
  }

  function stopCamera() {
    if (cameraStream) {
      cameraStream.getTracks().forEach((track) => track.stop());
      cameraStream = null;
    }
  }

  $$('.mode-tab').forEach((button) => {
    button.addEventListener('click', () => {
      $$('.mode-tab').forEach((btn) => btn.classList.remove('active'));
      button.classList.add('active');
      const mode = button.dataset.mode;
      $$('.mode-panel').forEach((panel) => panel.classList.remove('active'));
      $(`#${mode}-mode`).classList.add('active');
      resetResultError();
    });
  });

  if (imageInput) {
    imageInput.addEventListener('change', () => {
      const file = imageInput.files[0];
      setUploadPreview(file);
    });
  }

  if (dropzone) {
    ['dragenter', 'dragover'].forEach((eventName) => {
      dropzone.addEventListener(eventName, (event) => {
        event.preventDefault();
        dropzone.classList.add('drag-over');
      });
    });

    ['dragleave', 'drop'].forEach((eventName) => {
      dropzone.addEventListener(eventName, (event) => {
        event.preventDefault();
        dropzone.classList.remove('drag-over');
      });
    });

    dropzone.addEventListener('drop', (event) => {
      const file = event.dataTransfer.files[0];
      setUploadPreview(file);
    });
  }

  if (clearUpload) {
    clearUpload.addEventListener('click', resetUploadState);
  }

  if (form) {
    form.addEventListener('submit', (event) => {
      event.preventDefault();
      if (!selectedFile) {
        showError('Please choose an image first.');
        return;
      }
      sendForPrediction(selectedFile);
    });
  }

  if (openCamera) {
    openCamera.addEventListener('click', async () => {
      resetResultError();
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        showError('Camera access is not supported in this browser.');
        return;
      }
      try {
        stopCamera();
        cameraStream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: 'environment' },
          audio: false,
        });
        video.srcObject = cameraStream;
        show(video);
        hide(cameraPreview);
        captureImage.disabled = false;
      } catch (error) {
        showError('Camera permission was denied or no camera was found.');
      }
    });
  }

  if (captureImage) {
    captureImage.addEventListener('click', () => {
      if (!cameraStream) {
        showError('Please open the camera first.');
        return;
      }
      const width = video.videoWidth || 640;
      const height = video.videoHeight || 480;
      canvas.width = width;
      canvas.height = height;
      const context = canvas.getContext('2d');
      context.drawImage(video, 0, 0, width, height);
      canvas.toBlob((blob) => {
        capturedBlob = blob;
        cameraPreview.src = URL.createObjectURL(blob);
        show(cameraPreview);
        hide(video);
        analyzeCamera.disabled = false;
      }, 'image/jpeg', 0.92);
    });
  }

  if (analyzeCamera) {
    analyzeCamera.addEventListener('click', () => {
      if (!capturedBlob) {
        showError('Please capture an image first.');
        return;
      }
      const cameraFile = new File([capturedBlob], `camera_capture_${Date.now()}.jpg`, { type: 'image/jpeg' });
      sendForPrediction(cameraFile);
    });
  }

  if (uploadAnother) {
    uploadAnother.addEventListener('click', () => {
      resetUploadState();
      resetResultError();
      hide(resultContent);
      show(emptyResult);
      window.scrollTo({ top: 0, behavior: 'smooth' });
    });
  }

  window.addEventListener('beforeunload', stopCamera);
})();
