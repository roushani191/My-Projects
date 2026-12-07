
const imageInput = document.getElementById("imageInput");
const browseButton = document.getElementById("browseButton");
const uploadArea = document.getElementById("uploadArea");

const previewArea = document.getElementById("previewArea");
const previewImage = document.getElementById("previewImage");

const removeButton = document.getElementById("removeButton");
const predictButton = document.getElementById("predictButton");

const statusMessage = document.getElementById("statusMessage");
const resultArea = document.getElementById("resultArea");

const cameraButton = document.getElementById("cameraButton");
const cameraVideo = document.getElementById("cameraVideo");
const cameraCanvas = document.getElementById("cameraCanvas");

const captureButton = document.getElementById("captureButton");
const stopCameraButton = document.getElementById("stopCameraButton");

let selectedFile = null;
let cameraStream = null;


function selectFile(file) {

    if (!file || !file.type.startsWith("image/")) {
        statusMessage.textContent = "Please select a valid image.";
        return;
    }

    if (file.size > 10 * 1024 * 1024) {
        statusMessage.textContent = "Image must be smaller than 10 MB.";
        return;
    }

    selectedFile = file;

    const imageURL = URL.createObjectURL(file);

    previewImage.src = imageURL;
    previewArea.style.display = "block";

    uploadArea.style.display = "none";

    predictButton.disabled = false;

    resultArea.style.display = "none";
    statusMessage.textContent = "Image selected successfully.";

}


browseButton.addEventListener("click", () => {
    imageInput.click();
});


imageInput.addEventListener("change", (event) => {

    const file = event.target.files[0];

    if (file) {
        selectFile(file);
    }

});


uploadArea.addEventListener("dragover", (event) => {

    event.preventDefault();
    uploadArea.classList.add("dragging");

});


uploadArea.addEventListener("dragleave", () => {

    uploadArea.classList.remove("dragging");

});


uploadArea.addEventListener("drop", (event) => {

    event.preventDefault();

    uploadArea.classList.remove("dragging");

    const file = event.dataTransfer.files[0];

    if (file) {
        selectFile(file);
    }

});


removeButton.addEventListener("click", () => {

    selectedFile = null;

    imageInput.value = "";

    previewImage.removeAttribute("src");

    previewArea.style.display = "none";
    uploadArea.style.display = "block";

    predictButton.disabled = true;

    resultArea.style.display = "none";

    statusMessage.textContent = "";

});


async function openCamera() {

    try {

        cameraStream = await navigator.mediaDevices.getUserMedia({
            video: {
                facingMode: "environment"
            }
        });

        cameraVideo.srcObject = cameraStream;

        cameraVideo.hidden = false;
        captureButton.hidden = false;
        stopCameraButton.hidden = false;

        cameraButton.hidden = true;

    } catch (error) {

        statusMessage.textContent =
            "Unable to access webcam. Please allow camera permission.";

    }

}


cameraButton.addEventListener("click", openCamera);


captureButton.addEventListener("click", () => {

    if (!cameraStream) return;

    cameraCanvas.width = cameraVideo.videoWidth;
    cameraCanvas.height = cameraVideo.videoHeight;

    const context = cameraCanvas.getContext("2d");

    context.drawImage(
        cameraVideo,
        0,
        0,
        cameraCanvas.width,
        cameraCanvas.height
    );

    cameraCanvas.toBlob((blob) => {

        if (!blob) return;

        const file = new File(
            [blob],
            "webcam-capture.jpg",
            { type: "image/jpeg" }
        );

        selectFile(file);

        stopCamera();

    }, "image/jpeg");

});


function stopCamera() {

    if (cameraStream) {

        cameraStream.getTracks().forEach(track => track.stop());

        cameraStream = null;

    }

    cameraVideo.srcObject = null;

    cameraVideo.hidden = true;
    captureButton.hidden = true;
    stopCameraButton.hidden = true;

    cameraButton.hidden = false;

}


stopCameraButton.addEventListener("click", stopCamera);


predictButton.addEventListener("click", async () => {

    if (!selectedFile) return;

    const formData = new FormData();

    formData.append("image", selectedFile);

    predictButton.disabled = true;

    statusMessage.textContent = "Analyzing image... Please wait.";

    resultArea.style.display = "none";

    try {

        const response = await fetch("/predict", {
            method: "POST",
            body: formData
        });

        const result = await response.json();

        if (!response.ok) {
            throw new Error(result.error || "Prediction failed.");
        }

        document.getElementById("categoryResult").textContent =
            result.category;

        document.getElementById("confidenceResult").textContent =
            result.confidence + "%";

        document.getElementById("binResult").textContent =
            result.bin;

        document.getElementById("descriptionResult").textContent =
            result.description;

        resultArea.style.display = "block";

        statusMessage.textContent = "Classification completed successfully.";

        resultArea.scrollIntoView({
            behavior: "smooth",
            block: "center"
        });

    } catch (error) {

        statusMessage.textContent = error.message;

    } finally {

        predictButton.disabled = false;

    }

});
