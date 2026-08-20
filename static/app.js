const stateUrl = "/api/state";
// import {
//   FaceLandmarker,
//   FilesetResolver
// } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/vision_bundle.mjs";
const MEDIAPIPE_VERSION = "0.10.21";
const MEDIAPIPE_BASE = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MEDIAPIPE_VERSION}`;

const els = {
    runIndicator: document.querySelector("#run-indicator"),
    sourceType: document.querySelector("#source-type"),
    fileInput: document.querySelector("#file-input"),
    fileButtonLabel: document.querySelector("#file-button-label"),
    sourceName: document.querySelector("#source-name"),
    startButton: document.querySelector("#start-button"),
    resetButton: document.querySelector("#reset-button"),
    cameraToggle: document.querySelector("#camera-toggle"),
    realtimeToggle: document.querySelector("#realtime-toggle"),
    configButton: document.querySelector("#config-button"),
    configDialog: document.querySelector("#config-dialog"),
    configForm: document.querySelector("#config-form"),
    configCancel: document.querySelector("#config-cancel"),
    configReset: document.querySelector("#config-reset"),
    segmentLengthInput: document.querySelector("#segment-length-input"),
    segmentLengthRange: document.querySelector("#segment-length-range"),
    overlapInput: document.querySelector("#overlap-input"),
    overlapRange: document.querySelector("#overlap-range"),
    metricSource: document.querySelector("#metric-source"),
    metricRoi: document.querySelector("#metric-roi"),
    metricHeartRate: document.querySelector("#metric-heart-rate"),
    previewFrame: document.querySelector("#preview-frame"),
    previewImage: document.querySelector("#preview-image"),
    previewLabel: document.querySelector("#preview-label"),
    statusText: document.querySelector("#status-text"),
    progressBar: document.querySelector("#progress-bar"),
    frameCounter: document.querySelector("#frame-counter"),
    progressValue: document.querySelector("#progress-value"),
    plotSource: document.querySelector("#plot-source"),
    waveChart: document.querySelector("#wave-chart"),
    heartChart: document.querySelector("#heart-chart"),
    periodogramChart: document.querySelector("#periodogram-chart"),
};

let configDialogDirty = false;

const CONFIG_BOUNDS = {
    segLength: { min: 128, max: 2048 },
    strapLen: { min: 1, max: 99 },
};
let appState = null;
let suppressEvents = false;
let browserCameraStream = null;
let browserCameraVideo = null;
let browserCameraButton = null;
let faceLandmarker;
let faceLandmarkerPromise = null;
let faceRoiCanvas = null;
let faceRoiCtx = null;
async function getFaceLandmarker() {
    if (!faceLandmarkerPromise) {
        faceLandmarkerPromise = (async () => {
            const { FaceLandmarker, FilesetResolver } = await import(
                `${MEDIAPIPE_BASE}/vision_bundle.mjs`
            );

            const vision = await FilesetResolver.forVisionTasks(
                `${MEDIAPIPE_BASE}/wasm`
            );

            return FaceLandmarker.createFromOptions(vision, {
                baseOptions: {
                    modelAssetPath:
                        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
                    delegate: "GPU",
                },
                runningMode: "IMAGE",
                numFaces: 1,
            });

            try {
                return await FaceLandmarker.createFromOptions(vision, options);
            } catch {
                options.baseOptions.delegate = "CPU";
                return FaceLandmarker.createFromOptions(vision, options);
            }
        })();
    }

    return faceLandmarkerPromise;
}

async function meanRgbFromMediaPipeRoi(frame) {
    if (!frame || !frame.rgba || !frame.width || !frame.height) {
        return null;
    }

    const faceLandmarker = await getFaceLandmarker();

    if (!faceRoiCanvas) {
        faceRoiCanvas = document.createElement("canvas");
        faceRoiCtx = faceRoiCanvas.getContext("2d", { willReadFrequently: true });
    }

    faceRoiCanvas.width = frame.width;
    faceRoiCanvas.height = frame.height;

    const imageData = new ImageData(
        new Uint8ClampedArray(frame.rgba),
        frame.width,
        frame.height
    );

    faceRoiCtx.putImageData(imageData, 0, 0);

    const result = faceLandmarker.detect(faceRoiCanvas);
    const landmarks = result.faceLandmarks?.[0];

    if (!landmarks) {
        return null;
    }

    let minX = frame.width;
    let minY = frame.height;
    let maxX = 0;
    let maxY = 0;

    for (const point of landmarks) {
        const x = point.x * frame.width;
        const y = point.y * frame.height;

        minX = Math.min(minX, x);
        minY = Math.min(minY, y);
        maxX = Math.max(maxX, x);
        maxY = Math.max(maxY, y);
    }

    const faceWidth = maxX - minX;
    const faceHeight = maxY - minY;

    const rois = [
        {
            x: minX + faceWidth * 0.18,
            y: minY + faceHeight * 0.42,
            width: faceWidth * 0.22,
            height: faceHeight * 0.22,
        },
        {
            x: minX + faceWidth * 0.60,
            y: minY + faceHeight * 0.42,
            width: faceWidth * 0.22,
            height: faceHeight * 0.22,
        },
    ];

    let r = 0;
    let g = 0;
    let b = 0;
    let count = 0;

    for (const roi of rois) {
        const x0 = Math.max(0, Math.floor(roi.x));
        const y0 = Math.max(0, Math.floor(roi.y));
        const x1 = Math.min(frame.width, Math.floor(roi.x + roi.width));
        const y1 = Math.min(frame.height, Math.floor(roi.y + roi.height));

        for (let y = y0; y < y1; y += 1) {
            for (let x = x0; x < x1; x += 1) {
                const index = (y * frame.width + x) * 4;

                r += frame.rgba[index];
                g += frame.rgba[index + 1];
                b += frame.rgba[index + 2];
                count += 1;
            }
        }
    }

    if (count === 0) {
        return null;
    }

    return {
        r: r / count,
        g: g / count,
        b: b / count,
        count,
        rois,
        faceBox: {
            x: minX,
            y: minY,
            width: faceWidth,
            height: faceHeight,
        },
    };
}
// async function initFaceLandmarker() {
//   const vision = await FilesetResolver.forVisionTasks(
//     "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm"
//   );

//   faceLandmarker = await FaceLandmarker.createFromOptions(vision, {
//     baseOptions: {
//       modelAssetPath:
//         "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
//       delegate: "GPU",
//     },
//     runningMode: "VIDEO",
//     numFaces: 1,
//   });
// }
function sourceLabel(sourceType) {
    if (sourceType === "video") return "Видео";
    if (sourceType === "cam") return "Камера";
    return "TXT";
}

async function requestJson(url, options = {}) {
    const response = await fetch(url, {
        headers: options.body instanceof FormData ? undefined : { "Content-Type": "application/json" },
        ...options,
    });

    if (!response.ok) {
        throw new Error(`${response.status} ${response.statusText}`);
    }

    return response.json();
}

async function postJson(url, body) {
    return requestJson(url, { method: "POST", body: JSON.stringify(body) });
}

function setButtonLabel(button, label) {
    const span = button.querySelector("span");
    if (span) span.textContent = label;
}
function normalizeConfigValue(value, bounds, fallback) {
    const numericValue = Number(value);
    if (!Number.isFinite(numericValue)) return fallback;
    return Math.min(bounds.max, Math.max(bounds.min, Math.round(numericValue)));
}

function renderConfigControls(config = {}) {
    if (!els.segmentLengthInput || (els.configDialog?.open && configDialogDirty)) {
        return;
    }

    const segLength = normalizeConfigValue(
        config.segLength,
        CONFIG_BOUNDS.segLength,
        CONFIG_BOUNDS.segLength.min,
    );
    const strapLen = normalizeConfigValue(
        config.strapLen,
        CONFIG_BOUNDS.strapLen,
        CONFIG_BOUNDS.strapLen.min,
    );

    els.segmentLengthInput.value = String(segLength);
    els.segmentLengthRange.value = String(segLength);
    els.overlapInput.value = String(strapLen);
    els.overlapRange.value = String(strapLen);
}

function syncRangeFromNumber(input, range, bounds) {
    const value = Number(input.value);
    if (!Number.isFinite(value)) return;

    range.value = String(normalizeConfigValue(value, bounds, bounds.min));
    configDialogDirty = true;
}

function syncNumberFromRange(input, range) {
    input.value = range.value;
    configDialogDirty = true;
}

function readConfigForm() {
    const segLength = normalizeConfigValue(
        els.segmentLengthInput.value,
        CONFIG_BOUNDS.segLength,
        CONFIG_BOUNDS.segLength.min,
    );
    const strapLen = normalizeConfigValue(
        els.overlapInput.value,
        CONFIG_BOUNDS.strapLen,
        CONFIG_BOUNDS.strapLen.min,
    );

    return { segLength, strapLen };
}

async function openConfigDialog() {
    const config = appState?.config || await requestJson("/api/config");
    configDialogDirty = false;
    renderConfigControls(config);
    els.configDialog.showModal();
}

function closeConfigDialog() {
    if (els.configDialog?.open) {
        els.configDialog.close();
    }
}

async function submitConfig(event) {
    event.preventDefault();

    const payload = readConfigForm();
    const state = await postJson("/api/config", payload);
    configDialogDirty = false;
    closeConfigDialog();
    renderState(state);
}


function renderState(state) {
    appState = state;
    suppressEvents = true;

    els.sourceType.value = state.sourceType;
    els.plotSource.value = state.plotSource === "rPPG" ? "rPPG" : "PW";
    els.cameraToggle.checked = state.cameraEnabled;
    els.realtimeToggle.checked = state.realtimeEnabled;
    renderConfigControls(state.config);

    suppressEvents = false;

    els.runIndicator.classList.toggle("is-running", state.running);
    els.startButton.classList.toggle("is-paused", state.running);
    setButtonLabel(els.startButton, state.running ? "Пауза" : "Старт");

    els.fileButtonLabel.textContent = state.sourceType === "video" ? "Открыть видео" : "Открыть TXT";
    els.sourceName.textContent = state.sourceName || "Источник не выбран";
    els.metricSource.textContent = sourceLabel(state.sourceType);
    els.metricRoi.textContent = state.roiStatus || "ожидание";
    els.metricHeartRate.textContent = typeof state.heartRate === "number" ? `${state.heartRate.toFixed(1)} уд/мин` : "--";
    els.previewLabel.textContent = state.sourceType === "txt" ? "Текстовый сигнал" : sourceLabel(state.sourceType);

    const hasServerFrame = Boolean(state.frameAvailable) && state.sourceType !== "txt";
    if (browserCameraStream) {
        showBrowserCameraPreview();
    } else {
        hideBrowserCameraPreview(false);
        els.previewFrame.classList.toggle("has-image", hasServerFrame);
        if (hasServerFrame) {
            const version = String(state.frameVersion || 0);
            if (els.previewImage.dataset.version !== version) {
                console.log("setting new frame")
                els.previewImage.src = `/api/frame?v=${encodeURIComponent(version)}`;
                els.previewImage.dataset.version = version;
            }
        } else {
            els.previewImage.removeAttribute("src");
            els.previewImage.dataset.version = "";
        }
    }

    els.statusText.textContent = state.status || "Ожидание";
    els.statusText.classList.toggle("is-warning", /ошибка|не удалось|нет/i.test(state.status || ""));
    els.progressBar.style.width = `${Math.max(0, Math.min(100, state.progress || 0))}%`;
    els.frameCounter.textContent = `${state.frameCounter || 0} / ${state.segLength || 0}`;
    els.progressValue.textContent = `${state.progress || 0}%`;

    drawAllCharts();
}

async function refreshState() {
    try {
        const state = await requestJson(stateUrl);
        renderState(state);
    } catch (error) {
        els.statusText.textContent = `API недоступен: ${error.message}`;
        els.statusText.classList.add("is-warning");
    }
}

function setupCanvas(canvas) {
    const rect = canvas.getBoundingClientRect();
    const width = Math.max(240, Math.floor(rect.width));
    const height = Math.max(170, Math.floor(rect.height));
    const dpr = window.devicePixelRatio || 1;

    if (canvas.width !== Math.floor(width * dpr) || canvas.height !== Math.floor(height * dpr)) {
        canvas.width = Math.floor(width * dpr);
        canvas.height = Math.floor(height * dpr);
    }

    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, width, height };
}

function drawGrid(ctx, area) {
    ctx.strokeStyle = "#e6ebf2";
    ctx.lineWidth = 1;

    for (let i = 0; i <= 5; i += 1) {
        const x = area.left + (area.width * i) / 5;
        ctx.beginPath();
        ctx.moveTo(x, area.top);
        ctx.lineTo(x, area.bottom);
        ctx.stroke();
    }

    for (let i = 0; i <= 4; i += 1) {
        const y = area.top + (area.height * i) / 4;
        ctx.beginPath();
        ctx.moveTo(area.left, y);
        ctx.lineTo(area.right, y);
        ctx.stroke();
    }

    ctx.strokeStyle = "#9aa8bc";
    ctx.beginPath();
    ctx.moveTo(area.left, area.top);
    ctx.lineTo(area.left, area.bottom);
    ctx.lineTo(area.right, area.bottom);
    ctx.stroke();
}

function drawEmpty(ctx, width, height, text = "Ожидание данных") {
    ctx.fillStyle = "#667085";
    ctx.font = "600 13px Segoe UI, Arial, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(text, width / 2, height / 2);
}

function normalizeSeries(values) {
    if (!Array.isArray(values)) return [];
    return values.map(Number).filter(Number.isFinite);
}

function drawLineChart(canvas, color, yLabel, values) {
    const { ctx, width, height } = setupCanvas(canvas);
    ctx.clearRect(0, 0, width, height);
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, width, height);

    const area = {
        left: 52,
        top: 18,
        right: width - 18,
        bottom: height - 34,
    };
    area.width = area.right - area.left;
    area.height = area.bottom - area.top;

    drawGrid(ctx, area);

    ctx.fillStyle = "#667085";
    ctx.font = "12px Segoe UI, Arial, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("Время", area.left + area.width / 2, height - 10);
    ctx.save();
    ctx.translate(15, area.top + area.height / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText(yLabel, 0, 0);
    ctx.restore();

    const data = normalizeSeries(values);
    if (data.length < 2) {
        drawEmpty(ctx, width, height);
        return;
    }

    const min = Math.min(...data);
    const max = Math.max(...data);
    const span = Math.max(0.001, max - min);

    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.beginPath();

    data.forEach((value, index) => {
        const x = area.left + (area.width * index) / Math.max(1, data.length - 1);
        const y = area.bottom - ((value - min) / span) * area.height;
        if (index === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
    });

    ctx.stroke();
}

function drawPeriodogram(canvas, matrix) {
    const { ctx, width, height } = setupCanvas(canvas);
    ctx.clearRect(0, 0, width, height);
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, width, height);

    const area = {
        left: 54,
        top: 18,
        right: width - 18,
        bottom: height - 34,
    };
    area.width = area.right - area.left;
    area.height = area.bottom - area.top;

    drawGrid(ctx, area);

    ctx.fillStyle = "#667085";
    ctx.font = "12px Segoe UI, Arial, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("Сегмент", area.left + area.width / 2, height - 10);
    ctx.save();
    ctx.translate(15, area.top + area.height / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText("Гц", 0, 0);
    ctx.restore();

    const rows = Array.isArray(matrix) ? matrix.map(normalizeSeries).filter((row) => row.length > 0) : [];
    if (rows.length === 0) {
        drawEmpty(ctx, width, height);
        return;
    }

    const rowCount = rows.length;
    const colCount = Math.max(...rows.map((row) => row.length));
    const values = rows.flat();
    const min = Math.min(...values);
    const max = Math.max(...values);
    const span = Math.max(0.001, max - min);
    const cellW = area.width / colCount;
    const cellH = area.height / rowCount;

    rows.forEach((row, rowIndex) => {
        for (let col = 0; col < colCount; col += 1) {
            const raw = row[Math.min(col, row.length - 1)] ?? 0;
            const value = Math.max(0, Math.min(1, (raw - min) / span));
            const hue = 210 - value * 160;
            const light = 42 + value * 22;
            ctx.fillStyle = `hsl(${hue}, 72%, ${light}%)`;
            ctx.fillRect(area.left + col * cellW, area.top + rowIndex * cellH, Math.ceil(cellW), Math.ceil(cellH));
        }
    });

    ctx.strokeStyle = "#9aa8bc";
    ctx.strokeRect(area.left, area.top, area.width, area.height);
}

function drawAllCharts() {
    const chartData = appState?.chartData || {};
    drawLineChart(els.waveChart, "#0f766e", appState?.plotSource === "rPPG" ? "ДФПГ" : "CR", chartData.wave);
    drawLineChart(els.heartChart, "#2563eb", "уд/мин", chartData.heartRate);
    drawLineChart(els.periodogramChart,"#2563eb", "Гц", chartData.pgm[0].slice(0,chartData.pgm[0].length/2));
}

function ensureBrowserCameraButton() {
    if (browserCameraButton) return browserCameraButton;

    browserCameraButton = document.createElement("button");
    browserCameraButton.id = "browser-camera-button";
    browserCameraButton.type = "button";
    browserCameraButton.className = "button";
    browserCameraButton.innerHTML = `
        <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 7h3l1.6-2h6.8L17 7h3a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V9a2 2 0 0 1 2-2zm8 10a4 4 0 1 0 0-8 4 4 0 0 0 0 8zm0-2a2 2 0 1 1 0-4 2 2 0 0 1 0 4z"/></svg>
        <span>Камера браузера</span>
    `;
    browserCameraButton.addEventListener("click", () => toggleBrowserCamera().catch(showError));

    const controlRow = els.resetButton?.parentElement;
    if (controlRow) {
        controlRow.appendChild(browserCameraButton);
    }

    return browserCameraButton;
}

function ensureBrowserCameraVideo() {
    if (browserCameraVideo) return browserCameraVideo;

    browserCameraVideo = document.createElement("video");
    browserCameraVideo.id = "browser-camera-video";
    browserCameraVideo.autoplay = true;
    browserCameraVideo.muted = true;
    browserCameraVideo.playsInline = true;
    browserCameraVideo.style.display = "none";
    browserCameraVideo.style.width = "100%";
    browserCameraVideo.style.height = "100%";
    browserCameraVideo.style.objectFit = "contain";
    browserCameraVideo.style.background = "#000";
    els.previewFrame.insertBefore(browserCameraVideo, els.previewFrame.firstChild);

    return browserCameraVideo;
}

function setBrowserCameraButtonLabel(text) {
    ensureBrowserCameraButton().querySelector("span").textContent = text;
}
function captureVideoRgba(video) {
    if (!video || video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) {
        return null;
    }

    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;

    const ctx = canvas.getContext("2d");
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

    const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height);

    return {
        width: canvas.width,
        height: canvas.height,
        rgba: imageData.data, // Uint8ClampedArray, формат RGBA
    };
}
async function sendBrowserCameraRgbaFrame() {
    const frame = captureVideoRgba(browserCameraVideo);
    if (!frame) return;

    const bytes = frame.rgba.buffer.slice(
        frame.rgba.byteOffset,
        frame.rgba.byteOffset + frame.rgba.byteLength
    );

    await fetch("/api/browser-frame-rgba", {
        method: "POST",
        headers: {
            "Content-Type": "application/octet-stream",
            "X-Frame-Width": String(frame.width),
            "X-Frame-Height": String(frame.height),
            "X-Frame-Format": "RGBA",
        },
        body: bytes,
    });
}
async function sendMeanRgbToServer(meanRgb) {
    if (!meanRgb) {
        return null;
    }

    const payload = {
        r: meanRgb.r,
        g: meanRgb.g,
        b: meanRgb.b,
        count: meanRgb.count ?? null,
    };

    const response = await fetch("/api/browser-roi-sample", {
        method: "POST",
        headers: {
            "Content-Type": "application/json",
        },
        body: JSON.stringify(payload),
    });

    // if (!response.ok) {
    //     throw new Error(`ROI sample request failed: ${response.status} ${response.statusText}`);
    // }

    return response.json();
}
async function showBrowserCameraPreview() {
    // console.log("Sohwing Browser Frame")
    const video = ensureBrowserCameraVideo();

    // const canvas = document.createElement('canvas');
    // const context = canvas.getContext('2d');
    // context.drawImage(video, 0, 0, video.videoWidth, video.videoHeight);
    // const imageData = context.getImageData(0, 0, canvas.width, canvas.height);
    // const pixels = imageData.data; // Uint8ClampedArray, формат RGBA
    // canvas.toBlob((blob) => {
    //     if (!blob) return;

    //     const formData = new FormData();
    //     formData.append("frame", blob, "frame.jpg");

    //     fetch("/api/browser-frame", {
    //         method: "POST",
    //         body: formData,
    //     });
    // }, "image/jpeg", 0.75);
    // const state = await postJson("/api/addBrowserFrame", { Frame: pixels });
    // renderState(state);
    const frame = captureVideoRgba(video)
    if (!frame) return;
    // if (!faceLandmarker) initFaceLandmarker();
    const meanRgb = await meanRgbFromMediaPipeRoi(frame);
    if (meanRgb) {
        
        const state = await sendMeanRgbToServer(meanRgb);
            renderState(state);
    }
                        // const bytes = frame.rgba.buffer.slice(
                        //     frame.rgba.byteOffset,
                        //     frame.rgba.byteOffset + frame.rgba.byteLength
                        // );
                        // await fetch("/api/addBrowserFrame", {
                        //     method: "POST",
                        //     headers: {
                        //         "Content-Type": "application/octet-stream",
                        //         "X-Frame-Width": String(frame.width),
                        //         "X-Frame-Height": String(frame.height),
                        //         "X-Frame-Format": "RGBA",
                        //     },
                        //     body: bytes,
                        // });


    els.previewFrame.classList.add("has-image");
    els.previewImage.style.display = "none";
    video.style.display = "block";
    els.previewLabel.textContent = "Камера браузера";
}

function hideBrowserCameraPreview(stopStream) {
    if (stopStream && browserCameraStream) {
        browserCameraStream.getTracks().forEach((track) => track.stop());
        browserCameraStream = null;
    }

    if (browserCameraVideo) {
        browserCameraVideo.pause();
        if (stopStream) browserCameraVideo.srcObject = null;
        browserCameraVideo.style.display = "none";
    }

    els.previewImage.style.display = "";
    if (stopStream) {
        setBrowserCameraButtonLabel("Камера браузера");
    }
}

async function startBrowserCamera() {
    if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error("Браузер не поддерживает доступ к камере");
    }

    const video = ensureBrowserCameraVideo();
    browserCameraStream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "user" },
        audio: false,
    });
    video.srcObject = browserCameraStream;
    video.addEventListener("loadedmetadata", () => {
    if (video.videoWidth && video.videoHeight) {
        els.previewFrame.style.aspectRatio = `${video.videoWidth} / ${video.videoHeight}`;
    }
});
    await video.play().catch(() => {});
    showBrowserCameraPreview();
    setBrowserCameraButtonLabel("Выключить камеру");
    els.statusText.textContent = "Камера браузера включена";
    els.statusText.classList.remove("is-warning");
}

function stopBrowserCamera() {
    hideBrowserCameraPreview(true);
    els.statusText.textContent = "Камера браузера выключена";
    els.statusText.classList.remove("is-warning");
}

async function toggleBrowserCamera() {
    if (browserCameraStream) {
        stopBrowserCamera();
        return;
    }
    await startBrowserCamera();
}

async function onSourceChange() {
    if (suppressEvents) return;
    const state = await postJson("/api/source-type", { sourceType: els.sourceType.value });
    renderState(state);
}

async function onCameraToggle() {
    

    if (suppressEvents) return;
    const state = await postJson("/api/bicamera", { enabled: els.cameraToggle.checked });

    renderState(state);
}

async function onRealtimeToggle() {
    if (suppressEvents) return;
    const state = await postJson("/api/realtime", { enabled: els.realtimeToggle.checked });
    renderState(state);
}

async function onPlotChange() {
    if (suppressEvents) return;
    const state = await postJson("/api/plot-source", { plotSource: els.plotSource.value });
    renderState(state);
}

async function onUpload() {
    const file = els.fileInput.files?.[0];
    if (!file) return;

    const formData = new FormData();
    formData.append("file", file);

    const state = await requestJson("/api/upload", { method: "POST", body: formData });
    renderState(state);
    els.fileInput.value = "";
}

function bindEvents() {
    ensureBrowserCameraButton();
    ensureBrowserCameraVideo();

    els.sourceType.addEventListener("change", () => onSourceChange().catch(showError));
    els.cameraToggle.addEventListener("change", () => onCameraToggle().catch(showError));
    els.realtimeToggle.addEventListener("change", () => onRealtimeToggle().catch(showError));
    els.plotSource.addEventListener("change", () => onPlotChange().catch(showError));
    els.fileInput.addEventListener("change", () => onUpload().catch(showError));
    els.configButton.addEventListener("click", () => openConfigDialog().catch(showError));
    els.configCancel.addEventListener("click", closeConfigDialog);
    els.configForm.addEventListener("submit", (event) => submitConfig(event).catch(showError));
    els.configReset.addEventListener("click", (event) => {
        event.preventDefault();
        renderConfigControls(appState?.config);
        configDialogDirty = false;
    });
    els.segmentLengthInput.addEventListener("input", () => {
        syncRangeFromNumber(els.segmentLengthInput, els.segmentLengthRange, CONFIG_BOUNDS.segLength);
    });
    els.segmentLengthRange.addEventListener("input", () => {
        syncNumberFromRange(els.segmentLengthInput, els.segmentLengthRange);
    });
    els.overlapInput.addEventListener("input", () => {
        syncRangeFromNumber(els.overlapInput, els.overlapRange, CONFIG_BOUNDS.strapLen);
    });
    els.overlapRange.addEventListener("input", () => {
        syncNumberFromRange(els.overlapInput, els.overlapRange);
    });
    els.configDialog.addEventListener("close", () => {
        configDialogDirty = false;
    });

    els.startButton.addEventListener("click", async () => {
        try {
            const state = await requestJson("/api/control/toggle", { method: "POST" });
            renderState(state);
        } catch (error) {
            showError(error);
        }
    });

    els.resetButton.addEventListener("click", async () => {
        try {
            const state = await requestJson("/api/control/reset", { method: "POST" });
            renderState(state);
        } catch (error) {
            showError(error);
        }
    });

    els.previewImage.addEventListener("error", () => {
        els.previewFrame.classList.remove("has-image");
    });

    window.addEventListener("resize", drawAllCharts);
}

function showError(error) {
    els.statusText.textContent = `Ошибка: ${error.message}`;
    els.statusText.classList.add("is-warning");
}

bindEvents();
refreshState();

setInterval(refreshState, 30);


