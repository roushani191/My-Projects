
document.addEventListener("DOMContentLoaded", function () {

    // =====================================
    // 1. GET HTML ELEMENTS
    // =====================================

    const imageInput = document.getElementById("imageInput");
    const uploadArea = document.getElementById("uploadArea");
    const browseBtn = document.getElementById("browseBtn");

    const previewImage = document.getElementById("previewImage");
    const previewContainer = document.getElementById("previewContainer");

    const openCameraBtn = document.getElementById("openCameraBtn");
    const captureBtn = document.getElementById("captureBtn");
    const closeCameraBtn = document.getElementById("closeCameraBtn");

    const video = document.getElementById("video");
    const canvas = document.getElementById("canvas");

    const analyzeBtn = document.getElementById("analyzeBtn");

    const resultSection = document.getElementById("resultSection");
    const resultCategory = document.getElementById("resultCategory");
    const resultConfidence = document.getElementById("resultConfidence");
    const resultBin = document.getElementById("resultBin");
    const resultDescription = document.getElementById("resultDescription");

    const statusMessage = document.getElementById("statusMessage");

    // =====================================
    // 2. VARIABLES
    // =====================================

    let selectedFile = null;
    let cameraStream = null;

    // =====================================
    // 3. CHECK REQUIRED ELEMENTS
    // =====================================

    if (!imageInput || !analyzeBtn) {
        console.error("Required HTML elements are missing. Check element IDs.");
        return;
    }

    // =====================================
    // 4. DISPLAY STATUS MESSAGE
    // =====================================

    function showMessage(message, isError = false) {
        if (!statusMessage) {
            console.log(message);
            return;
        }

        statusMessage.textContent = message;
        statusMessage.style.display = "block";
        statusMessage.style.color = isError ? "#dc2626" : "#15803d";
    }

    // =====================================
    // 5. IMAGE PREVIEW
    // =====================================

    function displayPreview(file) {

        if (!file) return;

        if (!file.type.startsWith("image/")) {
            showMessage("Please select a valid image.", true);
            return;
        }

        if (file.size > 10 * 1024 * 1024) {
            showMessage("Image size must be less than 10 MB.", true);
            return;
        }

        selectedFile = file;

        const imageURL = URL.createObjectURL(file);

        if (previewImage) {
            previewImage.src = imageURL;
            previewImage.style.display = "block";
        }

        if (previewContainer) {
            previewContainer.style.display = "block";
        }

        if (resultSection) {
            resultSection.style.display = "none";
        }

        showMessage("Image selected successfully!");
    }

    // =====================================
    // 6. BROWSE IMAGE BUTTON
    // =====================================

    if (browseBtn) {
        browseBtn.addEventListener("click", function () {
            imageInput.click();
        });
    }

    imageInput.addEventListener("change", function (event) {

        const file = event.target.files[0];

        if (file) {
            displayPreview(file);
        }
    });

    // =====================================
    // 7. DRAG AND DROP
    // =====================================

    if (uploadArea) {

        uploadArea.addEventListener("dragover", function (event) {
            event.preventDefault();
            uploadArea.classList.add("drag-over");
        });

        uploadArea.addEventListener("dragleave", function () {
            uploadArea.classList.remove("drag-over");
        });

        uploadArea.addEventListener("drop", function (event) {

            event.preventDefault();

            uploadArea.classList.remove("drag-over");

            const file = event.dataTransfer.files[0];

            if (file) {
                displayPreview(file);
            }
        });
    }

    // =====================================
    // 8. OPEN WEBCAM
    // =====================================

    if (openCameraBtn) {

        openCameraBtn.addEventListener("click", async function () {

            if (!navigator.mediaDevices ||
                !navigator.mediaDevices.getUserMedia) {

                showMessage(
                    "Your browser does not support webcam access.",
                    true
                );
                return;
            }

            try {

                cameraStream =
                    await navigator.mediaDevices.getUserMedia({
                        video: {
                            facingMode: "environment"
                        },
                        audio: false
                    });

                if (video) {
                    video.srcObject = cameraStream;
                    video.style.display = "block";
                    await video.play();
                }

                openCameraBtn.disabled = true;

                if (captureBtn) {
                    captureBtn.disabled = false;
                }

                if (closeCameraBtn) {
                    closeCameraBtn.disabled = false;
                }

                showMessage("Webcam opened successfully!");

            } catch (error) {

                console.error("Webcam error:", error);

                showMessage(
                    "Unable to access webcam. Please allow camera permission.",
                    true
                );
            }
        });
    }

    // =====================================
    // 9. CAPTURE PHOTO
    // =====================================

    if (captureBtn) {

        captureBtn.addEventListener("click", function () {

            if (!cameraStream || !video || !canvas) {
                showMessage("Please open the webcam first.", true);
                return;
            }

            if (video.videoWidth === 0) {
                showMessage("Camera is not ready yet.", true);
                return;
            }

            canvas.width = video.videoWidth;
            canvas.height = video.videoHeight;

            const context = canvas.getContext("2d");

            context.drawImage(
                video,
                0,
                0,
                canvas.width,
                canvas.height
            );

            canvas.toBlob(function (blob) {

                if (!blob) {
                    showMessage("Unable to capture photo.", true);
                    return;
                }

                const capturedFile = new File(
                    [blob],
                    "captured-waste.jpg",
                    { type: "image/jpeg" }
                );

                displayPreview(capturedFile);

                showMessage("Photo captured successfully!");

            }, "image/jpeg", 0.95);
        });
    }

    // =====================================
    // 10. CLOSE WEBCAM
    // =====================================

    function stopCamera() {

        if (cameraStream) {

            cameraStream.getTracks().forEach(function (track) {
                track.stop();
            });

            cameraStream = null;
        }

        if (video) {
            video.srcObject = null;
            video.style.display = "none";
        }

        if (openCameraBtn) {
            openCameraBtn.disabled = false;
        }

        if (captureBtn) {
            captureBtn.disabled = true;
        }

        if (closeCameraBtn) {
            closeCameraBtn.disabled = true;
        }
    }

    if (closeCameraBtn) {
        closeCameraBtn.addEventListener("click", function () {
            stopCamera();
            showMessage("Webcam closed.");
        });
    }

    // =====================================
    // 11. ANALYZE WASTE
    // =====================================

    if (analyzeBtn) {

        analyzeBtn.addEventListener("click", async function () {

            if (!selectedFile) {
                showMessage("Please upload or capture an image first.", true);
                return;
            }

            const formData = new FormData();

            formData.append("image", selectedFile);

            analyzeBtn.disabled = true;
            analyzeBtn.textContent = "Analyzing...";

            showMessage("Analyzing your waste image...");

            try {

                const response = await fetch("/predict", {
                    method: "POST",
                    body: formData
                });

                const data = await response.json();

                if (!response.ok) {
                    throw new Error(data.error || "Prediction failed.");
                }

                // Display prediction results

                if (resultCategory) {
                    resultCategory.textContent = data.category || "Unknown";
                }

                if (resultConfidence) {

                    let confidence = Number(data.confidence);

                    // Handle confidence returned as decimal or percentage
                    if (confidence <= 1) {
                        confidence = confidence * 100;
                    }

                    resultConfidence.textContent =
                        confidence.toFixed(2) + "%";
                }

                if (resultBin) {
                    resultBin.textContent = data.bin || "General Waste Bin";
                }

                if (resultDescription) {
                    resultDescription.textContent =
                        data.description || "No disposal information available.";
                }

                if (resultSection) {
                    resultSection.style.display = "block";
                    resultSection.scrollIntoView({
                        behavior: "smooth",
                        block: "center"
                    });
                }

                showMessage("Waste classification completed successfully!");

            } catch (error) {

                console.error("Prediction error:", error);

                showMessage(error.message, true);

            } finally {

                analyzeBtn.disabled = false;
                analyzeBtn.textContent = "Analyze Waste →";
            }
        });
    }

    // =====================================
    // 12. CLEANUP CAMERA ON PAGE EXIT
    // =====================================

    window.addEventListener("beforeunload", stopCamera);

    // =====================================
    // 13. INITIAL SETTINGS
    // =====================================

    if (captureBtn) captureBtn.disabled = true;
    if (closeCameraBtn) closeCameraBtn.disabled = true;

    console.log("EcoSort JavaScript loaded successfully!");

});
