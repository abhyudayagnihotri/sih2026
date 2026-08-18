document.addEventListener("DOMContentLoaded", () => {
    // DOM Elements
    const dropzone = document.getElementById("dropzone");
    const fileInput = document.getElementById("fileInput");
    const browseBtn = document.getElementById("browseBtn");
    const cameraBtn = document.getElementById("cameraBtn");
    const dropzoneContent = document.getElementById("dropzoneContent");
    const previewContainer = document.getElementById("previewContainer");
    const imagePreview = document.getElementById("imagePreview");
    const clearBtn = document.getElementById("clearBtn");
    const scanOverlay = document.getElementById("scanOverlay");

    // Camera Elements
    const cameraModal = document.getElementById("cameraModal");
    const webcamVideo = document.getElementById("webcamVideo");
    const cameraCanvas = document.getElementById("cameraCanvas");
    const snapBtn = document.getElementById("snapBtn");
    const closeCameraBtn = document.getElementById("closeCameraBtn");

    // Results Elements
    const resultsPlaceholder = document.getElementById("resultsPlaceholder");
    const resultsContent = document.getElementById("resultsContent");
    const samplesGrid = document.getElementById("samplesGrid");

    const resCategory = document.getElementById("resCategory");
    const resCommonName = document.getElementById("resCommonName");
    const resScientificName = document.getElementById("resScientificName");
    const resFamily = document.getElementById("resFamily");
    const resConfidence = document.getElementById("resConfidence");
    const gaugeCircle = document.getElementById("gaugeCircle");
    const candidateBars = document.getElementById("candidateBars");

    const resDescription = document.getElementById("resDescription");
    const resCompounds = document.getElementById("resCompounds");
    const resUses = document.getElementById("resUses");
    const resMarkers = document.getElementById("resMarkers");
    const resPrecautions = document.getElementById("resPrecautions");

    const samplePlants = [
        { id: "tulsi", name: "Tulsi" },
        { id: "neem", name: "Neem" },
        { id: "aloe_vera", name: "Aloe Vera" },
        { id: "ashwagandha", name: "Ashwagandha" },
        { id: "mint", name: "Mint" },
        { id: "brahmi", name: "Brahmi" },
        { id: "giloy", name: "Giloy" },
        { id: "moringa", name: "Moringa" },
        { id: "amla", name: "Amla" },
        { id: "curry_leaf", name: "Curry Leaf" },
        { id: "turmeric", name: "Turmeric" },
        { id: "ginger", name: "Ginger" }
    ];

    let mediaStream = null;

    // Initialize Preset Samples Gallery
    initSamplesGallery();

    function initSamplesGallery() {
        samplesGrid.innerHTML = "";
        samplePlants.forEach(plant => {
            const card = document.createElement("div");
            card.className = "sample-card";
            const sampleImgUrl = `/dataset/test/${plant.id}/${plant.id}_0.png`;
            card.innerHTML = `
                <img src="${sampleImgUrl}" alt="${plant.name}" onerror="this.src='/static/placeholder.png'">
                <span>${plant.name}</span>
            `;
            card.addEventListener("click", () => fetchAndAnalyzeSampleImage(sampleImgUrl, plant.name));
            samplesGrid.appendChild(card);
        });
    }

    // Drag and Drop Handling
    browseBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        fileInput.click();
    });

    fileInput.addEventListener("change", (e) => {
        if (e.target.files.length > 0) {
            handleFileSelect(e.target.files[0]);
        }
    });

    dropzone.addEventListener("dragover", (e) => {
        e.preventDefault();
        dropzone.classList.add("drag-over");
    });

    dropzone.addEventListener("dragleave", () => {
        dropzone.classList.remove("drag-over");
    });

    dropzone.addEventListener("drop", (e) => {
        e.preventDefault();
        dropzone.classList.remove("drag-over");
        if (e.dataTransfer.files.length > 0) {
            handleFileSelect(e.dataTransfer.files[0]);
        }
    });

    clearBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        resetUpload();
    });

    // Camera Controls
    cameraBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        openCamera();
    });

    closeCameraBtn.addEventListener("click", closeCamera);

    snapBtn.addEventListener("click", () => {
        const context = cameraCanvas.getContext("2d");
        cameraCanvas.width = webcamVideo.videoWidth;
        cameraCanvas.height = webcamVideo.videoHeight;
        context.drawImage(webcamVideo, 0, 0, cameraCanvas.width, cameraCanvas.height);
        
        cameraCanvas.toBlob((blob) => {
            const file = new File([blob], "camera_capture.jpg", { type: "image/jpeg" });
            closeCamera();
            handleFileSelect(file);
        }, "image/jpeg");
    });

    async function openCamera() {
        try {
            mediaStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" } });
            webcamVideo.srcObject = mediaStream;
            cameraModal.classList.remove("hidden");
        } catch (err) {
            alert("Unable to access camera: " + err.message);
        }
    }

    function closeCamera() {
        if (mediaStream) {
            mediaStream.getTracks().forEach(track => track.stop());
            mediaStream = null;
        }
        cameraModal.classList.add("hidden");
    }

    // Process Selected File
    function handleFileSelect(file) {
        if (!file.type.startsWith("image/")) {
            alert("Please select a valid image file (PNG/JPEG/WEBP).");
            return;
        }

        const reader = new FileReader();
        reader.onload = (e) => {
            imagePreview.src = e.target.result;
            dropzoneContent.classList.add("hidden");
            previewContainer.classList.remove("hidden");
            
            // Run Prediction API Call
            uploadAndPredict(file);
        };
        reader.readAsDataURL(file);
    }

    async function fetchAndAnalyzeSampleImage(url, plantName) {
        try {
            imagePreview.src = url;
            dropzoneContent.classList.add("hidden");
            previewContainer.classList.remove("hidden");

            const response = await fetch(url);
            const blob = await response.blob();
            const file = new File([blob], `${plantName}.png`, { type: blob.type || "image/png" });
            uploadAndPredict(file);
        } catch (err) {
            console.error("Failed to load sample image:", err);
        }
    }

    async function uploadAndPredict(file) {
        scanOverlay.classList.remove("hidden");
        resultsPlaceholder.classList.add("hidden");
        resultsContent.classList.add("hidden");

        const formData = new FormData();
        formData.append("file", file);

        try {
            const response = await fetch("/api/predict", {
                method: "POST",
                body: formData
            });

            if (!response.ok) {
                const errData = await response.json();
                throw new Error(errData.detail || "Prediction request failed.");
            }

            const data = await response.json();
            displayResults(data);
        } catch (err) {
            alert("Identification Error: " + err.message);
            resetUpload();
        } finally {
            scanOverlay.classList.add("hidden");
        }
    }

    function displayResults(data) {
        resultsPlaceholder.classList.add("hidden");
        resultsContent.classList.remove("hidden");

        const info = data.plant_info || {};
        const confPct = (data.confidence * 100).toFixed(1);

        resCategory.textContent = info.category || "Medicinal Plant";
        resCommonName.textContent = info.common_name || data.prediction_class.replace("_", " ").toUpperCase();
        resScientificName.textContent = info.scientific_name || "Botanical species";
        resFamily.textContent = `Family: ${info.family || "N/A"}`;
        resConfidence.textContent = `${confPct}%`;

        // Update Gauge Circle Conic Gradient
        gaugeCircle.style.background = `radial-gradient(circle, var(--bg-card) 60%, transparent 61%), conic-gradient(var(--accent) ${confPct}%, rgba(255, 255, 255, 0.1) ${confPct}%)`;

        // Render Top Candidates Progress Bars
        candidateBars.innerHTML = "";
        data.top_candidates.forEach(cand => {
            const pct = (cand.confidence * 100).toFixed(1);
            const item = document.createElement("div");
            item.className = "candidate-item";
            item.innerHTML = `
                <div class="candidate-info">
                    <span>${cand.common_name}</span>
                    <span>${pct}%</span>
                </div>
                <div class="bar-bg">
                    <div class="bar-fill" style="width: 0%;"></div>
                </div>
            `;
            candidateBars.appendChild(item);

            // Animate bar width
            setTimeout(() => {
                item.querySelector(".bar-fill").style.width = `${pct}%`;
            }, 50);
        });

        // Overview & Description
        resDescription.textContent = info.description || "No overview available for this species.";

        // Active Compounds Pills
        resCompounds.innerHTML = "";
        if (info.active_compounds && info.active_compounds.length > 0) {
            info.active_compounds.forEach(comp => {
                const pill = document.createElement("span");
                pill.className = "pill";
                pill.textContent = comp;
                resCompounds.appendChild(pill);
            });
        } else {
            resCompounds.innerHTML = "<span>N/A</span>";
        }

        // Traditional Uses List
        resUses.innerHTML = "";
        if (info.traditional_uses && info.traditional_uses.length > 0) {
            info.traditional_uses.forEach(use => {
                const li = document.createElement("li");
                li.textContent = use;
                resUses.appendChild(li);
            });
        } else {
            resUses.innerHTML = "<li>No recorded traditional uses.</li>";
        }

        // Visual Markers & Precautions
        resMarkers.textContent = info.visual_markers || "No specific visual markers recorded.";
        resPrecautions.textContent = info.precautions || "Standard botanical precautions apply.";
    }

    function resetUpload() {
        fileInput.value = "";
        imagePreview.src = "";
        previewContainer.classList.add("hidden");
        dropzoneContent.classList.remove("hidden");
        resultsContent.classList.add("hidden");
        resultsPlaceholder.classList.remove("hidden");
    }
});
