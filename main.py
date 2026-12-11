from pathlib import Path
from typing import Optional
import os
import re
import xml.etree.ElementTree as ET
import base64
import io
import gzip
import traceback
from datetime import datetime

import cv2
import numpy as np
import torch
import torch.nn as nn
import pydicom
import nibabel as nib
import segmentation_models_pytorch as smp

from PIL import Image, ImageDraw
from fastapi import FastAPI, UploadFile, File, HTTPException, Request, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles

from pdc_module import AdaptivePDC


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

# Frontend files (index.html, analysis.html, examine.html, about.html,
# newstyle.css, newscript.js, braintumor.jpg) are looked up in these folders,
# in order. Set ONCOFUSION_FRONTEND_DIR to force a specific folder.
FRONTEND_DIRS = [
    Path(p).resolve()
    for p in (
        [os.environ["ONCOFUSION_FRONTEND_DIR"]]
        if os.environ.get("ONCOFUSION_FRONTEND_DIR") else []
    ) + [
        BASE_DIR / "frontend",
        BASE_DIR / "templates",
        BASE_DIR / "static",
        BASE_DIR,
    ]
]
FRONTEND_ALLOWED_SUFFIXES = {
    ".html", ".css", ".js", ".jpg", ".jpeg", ".png", ".gif",
    ".svg", ".webp", ".ico", ".woff", ".woff2",
}
FRONTEND_PAGES = {
    "": "index.html",
    "index": "index.html",
    "home": "index.html",
    "analysis": "analysis.html",
    "examine": "examine.html",
    "about": "about.html",
}

# ------------------------------------------------------------
# GROUND TRUTH FOLDER
# Put your annotations here (searched recursively):
#   * INbreast XML files        (e.g. 20586908.xml)
#   * BraTS segmentation volumes (e.g. BraTS20_Training_001_seg.nii.gz)
# Override with the environment variable ONCOFUSION_GT_DIR.
# ------------------------------------------------------------
GROUND_TRUTH_DIR = Path(
    os.environ.get("ONCOFUSION_GT_DIR", str(BASE_DIR / "ground_truth"))
)

CLASSIFIER_PATH = BASE_DIR / "oncFusion_image_classifier.pth"
ROUTER_PATH = BASE_DIR / "oncFusion_multimodal_router.pth"
BRAIN_MODEL_PATH = BASE_DIR / "brain_unetplusplus_pdc_k3_best.pth"
# "Normal" view model. Change the filename here or set ONCOFUSION_BASIC_CNN_MODEL.
BASIC_CNN_PATH = Path(
    os.environ.get("ONCOFUSION_BASIC_CNN_MODEL", str(BASE_DIR / "basic_cnn_best.pth"))
)
BREAST_MODEL_PATH = BASE_DIR / "inbreast_unetplusplus_best.pth"
BREAST_PDC_ANALYSIS_PATH = BASE_DIR / "inbreast_unetplusplus_pdc_best.pth"

# Automatic ground-truth lookup roots. These can be overridden with environment variables.
# The backend searches recursively below these directories.
BREAST_GT_ROOT = Path(
    os.environ.get("ONCOFUSION_BREAST_GT_DIR", str(BASE_DIR / "data_test" / "breast"))
)
BRAIN_GT_ROOT = Path(
    os.environ.get("ONCOFUSION_BRAIN_GT_DIR", str(BASE_DIR / "data_test" / "brain"))
)

ENCODER = "resnet34"

BRAIN_SIZE = 256
BREAST_SIZE = 256

MAX_UPLOAD_BYTES = 200 * 1024 * 1024

# Feature channel used for the convolution sampling visualization (0 to 511).
PDC_VISUALIZATION_CHANNEL = 0

# Sampling grid colors.
GRID_COLOR = (255, 211, 78)       # Yellow
SAMPLE_COLOR = (155, 184, 232)    # Blue
CENTER_COLOR = (255, 0, 0)        # Red

# Display size for the 8x8 feature map.
PDC_DISPLAY_SIZE = 256

STATIC_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

app = FastAPI(
    title="OncoFusion API",
    description="Medical image upload and segmentation API",
    version="3.1.0",
)

# Allow the frontend to be opened from another local origin (e.g. Live Server).
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ============================================================
# 2. BREAST U-NET++ + PDC
# Architecture/state-dict keys remain compatible with training.
# ============================================================

class UNetPlusPlusWithPDC(nn.Module):

    def __init__(self):
        super().__init__()

        pretrained_model = smp.UnetPlusPlus(
            encoder_name="resnet34",
            encoder_weights=None,
            in_channels=1,
            classes=1
        )

        self.encoder = pretrained_model.encoder
        self.decoder = pretrained_model.decoder
        self.segmentation_head = pretrained_model.segmentation_head

        self.pdc = AdaptivePDC(
            in_channels=512,
            out_channels=512,
            dimensions=2
        )

        self.pdc_scale = nn.Parameter(torch.tensor(0.1))

    def _forward(self, x, return_pdc_features=False):

        features = list(self.encoder(x))
        deepest_feature = features[-1]

        if return_pdc_features:
            pdc_output, pdc_features = self.pdc(
                deepest_feature,
                return_features=True
            )
        else:
            pdc_output = self.pdc(deepest_feature)
            pdc_features = None

        features[-1] = deepest_feature + self.pdc_scale * pdc_output

        decoder_output = self.decoder(features)
        logits = self.segmentation_head(decoder_output)

        if return_pdc_features:
            return logits, pdc_features

        return logits

    def forward(self, x):
        return self._forward(x, return_pdc_features=False)

    def forward_with_pdc(self, x):
        return self._forward(x, return_pdc_features=True)


# ============================================================
# BRAIN U-NET++ + PDC
# ============================================================

class BrainUNetPlusPlusWithPDC(nn.Module):

    def __init__(self):
        super().__init__()

        base_model = smp.UnetPlusPlus(
            encoder_name=ENCODER,
            encoder_weights=None,
            in_channels=3,
            classes=1
        )

        self.encoder = base_model.encoder
        self.decoder = base_model.decoder
        self.segmentation_head = base_model.segmentation_head

        self.pdc = AdaptivePDC(
            in_channels=512,
            out_channels=512,
            dimensions=2
        )

        self.pdc_scale = nn.Parameter(torch.tensor(0.1))

    def _forward(self, x, return_pdc_features=False):

        features = list(self.encoder(x))
        deepest_feature = features[-1]

        if return_pdc_features:
            pdc_output, pdc_features = self.pdc(
                deepest_feature,
                return_features=True
            )
        else:
            pdc_output = self.pdc(deepest_feature)
            pdc_features = None

        features[-1] = deepest_feature + self.pdc_scale * pdc_output

        decoder_output = self.decoder(features)
        logits = self.segmentation_head(decoder_output)

        if return_pdc_features:
            return logits, pdc_features

        return logits

    def forward(self, x):
        return self._forward(x, False)

    def forward_with_pdc(self, x):
        return self._forward(x, True)


# ============================================================
# 3. CHECKPOINT STORAGE / LOADING
# ============================================================

checkpoints = {
    "classifier": None,
    "router": None,
    "brain": None,
    "basic_cnn": None,
    "breast": None,
    "breast_pdc_analysis": None,
}

seg_models = {}
checkpoint_errors = {}


def extract_state_dict(checkpoint):

    if isinstance(checkpoint, dict):
        for key in ("state_dict", "model_state_dict", "model", "model_state"):
            if isinstance(checkpoint.get(key), dict):
                return checkpoint[key]

    return checkpoint


def load_checkpoint(path: Path):

    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    checkpoint = torch.load(
        str(path),
        map_location=DEVICE,
        weights_only=False
    )

    print("Loaded checkpoint:", path.name)

    return checkpoint


def build_brain_model(checkpoint):

    sd = extract_state_dict(checkpoint)
    sd = {k.replace("module.", "", 1): v for k, v in sd.items()}

    model = BrainUNetPlusPlusWithPDC()
    model.load_state_dict(sd, strict=True)
    model = model.to(DEVICE).eval()

    print("Brain U-Net++ + PDC model ready.")
    print("Brain PDC scale:", model.pdc_scale.item())

    return {"model": model, "in_channels": 3, "classes": 1}


def build_basic_cnn_model(checkpoint):
    """
    Loads basic_cnn_best.pth for the "Normal" view.

    * If the file holds a whole pickled model (torch.save(model)), it is used directly.
    * If it holds only weights, the architecture class must be importable as
      `BasicCNN` from a file named basic_cnn.py next to main.py.
    """
    if isinstance(checkpoint, nn.Module):
        model = checkpoint
    else:
        try:
            from basic_cnn import BasicCNN
        except ImportError as exc:
            raise RuntimeError(
                "basic_cnn_best.pth contains only weights. Put the model class "
                "BasicCNN in basic_cnn.py next to main.py so it can be rebuilt."
            ) from exc

        sd = extract_state_dict(checkpoint)
        sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
        model = BasicCNN()
        model.load_state_dict(sd, strict=True)

    model = model.to(DEVICE).eval()
    return {"model": model}


def build_breast_model(checkpoint):
    """Plain U-Net++ used for breast segmentation (no PDC in prediction)."""
    sd = extract_state_dict(checkpoint)
    sd = {k.replace("module.", "", 1): v for k, v in sd.items()}

    model = smp.UnetPlusPlus(
        encoder_name=ENCODER,
        encoder_weights=None,
        in_channels=1,
        classes=1
    )
    model.load_state_dict(sd, strict=True)
    model = model.to(DEVICE).eval()
    return {"model": model, "in_channels": 1, "classes": 1}


def build_breast_pdc_analysis_model(checkpoint):
    """Separate PDC model used only to generate PDC analysis visualizations."""
    sd = extract_state_dict(checkpoint)
    sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
    model = UNetPlusPlusWithPDC()
    model.load_state_dict(sd, strict=True)
    model = model.to(DEVICE).eval()
    return {"model": model, "in_channels": 1, "classes": 1}


def initialize_checkpoints():

    paths = {
        "classifier": CLASSIFIER_PATH,
        "router": ROUTER_PATH,
        "brain": BRAIN_MODEL_PATH,
        "basic_cnn": BASIC_CNN_PATH,
        "breast": BREAST_MODEL_PATH,
        "breast_pdc_analysis": BREAST_PDC_ANALYSIS_PATH,
    }

    for name, path in paths.items():
        try:
            checkpoints[name] = load_checkpoint(path)
            checkpoint_errors.pop(name, None)
        except Exception as exc:
            checkpoints[name] = None
            checkpoint_errors[name] = str(exc)
            print(f"CHECKPOINT ERROR [{name}]: {exc}")

    if checkpoints["brain"] is not None:
        try:
            seg_models["brain"] = build_brain_model(checkpoints["brain"])
            print("Brain U-Net++ model ready.")
        except Exception as exc:
            checkpoint_errors["brain"] = str(exc)
            print("BRAIN MODEL BUILD ERROR:", exc)

    if checkpoints["basic_cnn"] is not None:
        try:
            seg_models["basic_cnn"] = build_basic_cnn_model(checkpoints["basic_cnn"])
            print("Basic CNN (normal) model ready.")
        except Exception as exc:
            checkpoint_errors["basic_cnn"] = str(exc)
            print("BASIC CNN BUILD ERROR:", exc)

    if checkpoints["breast"] is not None:
        try:
            seg_models["breast"] = build_breast_model(checkpoints["breast"])
            print("Breast plain U-Net++ segmentation model ready.")
        except Exception as exc:
            checkpoint_errors["breast"] = str(exc)
            print("BREAST MODEL BUILD ERROR:", exc)

    if checkpoints["breast_pdc_analysis"] is not None:
        try:
            seg_models["breast_pdc_analysis"] = build_breast_pdc_analysis_model(
                checkpoints["breast_pdc_analysis"]
            )
            print("Breast PDC analysis-only model ready.")
        except Exception as exc:
            checkpoint_errors["breast_pdc_analysis"] = str(exc)
            print("BREAST PDC ANALYSIS MODEL BUILD ERROR:", exc)


@app.on_event("startup")
async def startup_event():

    print("=" * 60)
    print("Starting OncoFusion")
    print("Device:", DEVICE)
    print("=" * 60)

    initialize_checkpoints()

    print("Segmentation models ready:", list(seg_models.keys()))
    print("Frontend index.html :", find_frontend_file("index.html"))
    print("Frontend newscript.js:", find_frontend_file("newscript.js"))
    print(
        "Ground-truth folder  :", GROUND_TRUTH_DIR,
        "(found)" if GROUND_TRUTH_DIR.exists() else "(NOT FOUND - create it)"
    )


# ============================================================
# 4. FRONTEND ROUTES / DEBUG
# ============================================================

def find_frontend_file(name: str) -> Optional[Path]:
    """Return a safe path to a frontend file, or None."""
    if not name or "\\" in name or name.startswith("/"):
        return None
    if Path(name).suffix.lower() not in FRONTEND_ALLOWED_SUFFIXES:
        return None
    for folder in FRONTEND_DIRS:
        candidate = (folder / name).resolve()
        try:
            candidate.relative_to(folder)
        except ValueError:
            continue  # path traversal attempt
        if candidate.is_file():
            return candidate
    return None


@app.middleware("http")
async def no_cache_frontend(request: Request, call_next):

    response = await call_next(request)

    path = request.url.path

    if not path.startswith(("/api", "/docs", "/openapi", "/redoc")):
        response.headers["Cache-Control"] = "no-store"

    return response


@app.get("/health")
async def health():

    return {
        "status": "running",
        "device": str(DEVICE),
        "cuda_available": torch.cuda.is_available()
    }


@app.get("/debug/frontend")
async def debug_frontend():

    names = [
        "index.html", "analysis.html", "examine.html", "about.html",
        "newscript.js", "newstyle.css", "braintumor.jpg",
    ]

    files = {}
    for name in names:
        path = find_frontend_file(name)
        files[name] = (
            {"exists": True, "path": str(path), "bytes": path.stat().st_size}
            if path else {"exists": False}
        )

    return {
        "main_py": str(Path(__file__).resolve()),
        "frontend_search_dirs": [str(d) for d in FRONTEND_DIRS],
        "files": files,
    }


@app.get("/api/v1/status")
async def model_status():

    return {
        "device": str(DEVICE),

        "checkpoints": {n: checkpoints[n] is not None for n in checkpoints},

        "segmentation_models_ready": {
            n: n in seg_models
            for n in ("brain", "basic_cnn", "breast", "breast_pdc_analysis")
        },

        "errors": checkpoint_errors,

        "inference_ready": len(seg_models) > 0,

        "ground_truth": ground_truth_summary(),

        "message": (
            "One DICOM -> Breast plain U-Net++ segmentation; separate PDC analysis visualization. "
            "FLAIR + T1ce + T2 NIfTI -> Brain U-Net++ + PDC model."
        )
    }


# ============================================================
# 5. UPLOAD READING
# ============================================================

async def read_upload(upload: UploadFile, label: str) -> bytes:

    content = await upload.read()

    if not content:
        raise HTTPException(400, f"{label}: uploaded file is empty.")

    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"{label}: file exceeds 200 MB limit.")

    return content


def read_dicom(content: bytes):

    dataset = pydicom.dcmread(io.BytesIO(content), force=False)

    if not hasattr(dataset, "PixelData"):
        raise ValueError("DICOM file has no pixel data.")

    array = dataset.pixel_array.astype(np.float32)

    if array.ndim != 2:
        raise ValueError("Expected a single 2D DICOM image.")

    photometric = str(getattr(dataset, "PhotometricInterpretation", ""))

    return array, photometric


def read_nifti(content: bytes, filename: str, label: str):

    if content[:2] == b"\x1f\x8b":
        try:
            content = gzip.decompress(content)
        except Exception as exc:
            raise ValueError(f"{label}: corrupt gzip file: {exc}") from exc

    image = None
    first_error = None

    for klass in (nib.Nifti1Image, nib.Nifti2Image):
        try:
            image = klass.from_bytes(content)
            break
        except Exception as exc:
            if first_error is None:
                first_error = exc

    if image is None:
        raise ValueError(f"{label}: invalid NIfTI file: {first_error}")

    array = np.array(image.dataobj, dtype=np.float32)

    if array.ndim == 4 and array.shape[3] == 1:
        array = array[..., 0]

    if array.ndim != 3:
        raise ValueError(f"{label}: expected 3D volume, got {array.ndim}D.")

    return np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0)


# ============================================================
# 6. PREPROCESSING
# ============================================================

def zscore_volume(volume: np.ndarray):

    nonzero = volume[volume > 0]

    if nonzero.size == 0:
        return np.zeros_like(volume)

    return (volume - nonzero.mean()) / (nonzero.std() + 1e-8)


def make_brain_slice(flair, t1ce, t2, z: int):

    img = np.stack(
        [flair[:, :, z], t1ce[:, :, z], t2[:, :, z]],
        axis=-1
    )

    img = (img - img.min()) / (img.max() - img.min() + 1e-8)

    return cv2.resize(
        img.astype(np.float32),
        (BRAIN_SIZE, BRAIN_SIZE),
        interpolation=cv2.INTER_LINEAR
    )


def preprocess_breast(array: np.ndarray):

    # Keep the existing backend preprocessing unchanged.
    a = array.astype(np.float32)
    a = a / max(float(a.max()), 1.0)

    a = cv2.resize(
        a,
        (BREAST_SIZE, BREAST_SIZE),
        interpolation=cv2.INTER_LINEAR
    )

    return a.astype(np.float32)


# ============================================================
# BREAST TUMOR MEASUREMENTS
# ============================================================

def calculate_breast_measurements(mask):
    """Calculate geometric measurements from a binary predicted mask."""

    binary_mask = (mask > 0).astype(np.uint8)
    height, width = binary_mask.shape

    tumor_area = int(np.count_nonzero(binary_mask))
    total_pixels = int(height * width)

    tumor_percentage = (
        (tumor_area / total_pixels) * 100.0 if total_pixels > 0 else 0.0
    )

    ys, xs = np.where(binary_mask > 0)

    if len(xs) > 0:
        x_min = int(xs.min())
        x_max = int(xs.max())
        y_min = int(ys.min())
        y_max = int(ys.max())

        bbox_width = x_max - x_min + 1
        bbox_height = y_max - y_min + 1

        centroid_x = round(float(np.mean(xs)), 2)
        centroid_y = round(float(np.mean(ys)), 2)
    else:
        x_min = 0
        y_min = 0
        bbox_width = 0
        bbox_height = 0
        centroid_x = None
        centroid_y = None

    contours, _ = cv2.findContours(
        binary_mask.copy(),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    perimeter = sum(cv2.arcLength(contour, True) for contour in contours)

    return {
        "image_width": width,
        "image_height": height,
        "tumor_area_pixels": tumor_area,
        "total_pixels": total_pixels,
        "tumor_percentage": round(tumor_percentage, 2),
        "bounding_box": {
            "x": x_min,
            "y": y_min,
            "width": bbox_width,
            "height": bbox_height
        },
        "centroid": {"x": centroid_x, "y": centroid_y},
        "perimeter_pixels": round(float(perimeter), 2)
    }


def print_breast_measurements(measurements):
    """Print breast-mask measurements to the running terminal."""

    print("\n")
    print("=" * 68)
    print("          ONCOFUSION - BREAST TUMOR MEASUREMENTS")
    print("=" * 68)

    print(
        f"Image dimensions       : {measurements['image_width']} x "
        f"{measurements['image_height']}"
    )
    print("-" * 68)
    print(f"Tumor area             : {measurements['tumor_area_pixels']} pixels")
    print(f"Total image area       : {measurements['total_pixels']} pixels")
    print(f"Tumor area percentage : {measurements['tumor_percentage']} %")

    print("-" * 68)
    print("BOUNDING BOX")
    bbox = measurements["bounding_box"]
    print(f"X coordinate           : {bbox['x']}")
    print(f"Y coordinate           : {bbox['y']}")
    print(f"Width                  : {bbox['width']} pixels")
    print(f"Height                 : {bbox['height']} pixels")

    print("-" * 68)
    print("CENTROID")
    centroid = measurements["centroid"]
    print(f"Centroid X             : {centroid['x']}")
    print(f"Centroid Y             : {centroid['y']}")

    print("-" * 68)
    print(f"Tumor perimeter        : {measurements['perimeter_pixels']} pixels")
    print("=" * 68)
    print("       END OF BREAST TUMOR MEASUREMENTS")
    print("=" * 68)
    print()


# ============================================================
# 7. IMAGE ENCODING
# ============================================================

def png_data_url(array: np.ndarray, mode="RGB"):

    buffer = io.BytesIO()

    # Pillow infers the mode from the array dtype/shape.
    Image.fromarray(array).save(buffer, format="PNG")

    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")

    return "data:image/png;base64," + encoded


def grayscale_png(gray: np.ndarray):

    g = np.nan_to_num(gray.astype(np.float32))

    lo, hi = np.percentile(g, [1, 99])

    g = ((g - lo) / (hi - lo + 1e-8)).clip(0, 1)

    image = (g * 255).astype(np.uint8)

    return png_data_url(image, mode="L")


def mask_png(mask: np.ndarray):

    image = mask.astype(np.uint8) * 255

    return png_data_url(image, mode="L")


# ============================================================
# GROUND-TRUTH EVALUATION
# ============================================================

def binary_evaluation(prediction: np.ndarray, ground_truth: np.ndarray):
    """Calculate binary segmentation metrics on aligned 2D masks."""
    pred = np.asarray(prediction).astype(bool)
    truth = np.asarray(ground_truth).astype(bool)

    if pred.shape != truth.shape:
        raise ValueError(
            f"Prediction and ground truth must have the same shape; "
            f"received {pred.shape} and {truth.shape}."
        )

    tp = int(np.logical_and(pred, truth).sum())
    fp = int(np.logical_and(pred, ~truth).sum())
    fn = int(np.logical_and(~pred, truth).sum())
    tn = int(np.logical_and(~pred, ~truth).sum())
    eps = 1e-8

    dice_denominator = (2 * tp + fp + fn)
    union = tp + fp + fn

    return {
        "available": True,
        "metrics": {
            "dice": round((2 * tp) / dice_denominator, 4) if dice_denominator else 1.0,
            "iou": round(tp / union, 4) if union else 1.0,
            "precision": round(tp / (tp + fp + eps), 4),
            "recall_sensitivity": round(tp / (tp + fn + eps), 4),
            "specificity": round(tn / (tn + fp + eps), 4),
            "accuracy": round((tp + tn) / (tp + tn + fp + fn + eps), 4),
        },
        "confusion_counts": {
            "true_positive": tp,
            "false_positive": fp,
            "false_negative": fn,
            "true_negative": tn
        },
        "evaluated_pixels": int(pred.size),
    }


def _numeric_identifier(value: str):
    """Return the first numeric identifier in a filename or DICOM tag."""
    match = re.search(r"\d+", str(value or ""))
    return match.group(0) if match else None


def _breast_search_roots():
    roots = [
        GROUND_TRUTH_DIR,
        BREAST_GT_ROOT,
        BASE_DIR / "data_test" / "breast" / "AllXML",
        BASE_DIR / "data_test" / "breast" / "AllROI",
        BASE_DIR / "INbreast_Release" / "AllXML",
        BASE_DIR / "AllXML",
    ]
    # Keep order while removing duplicate paths.
    return list(dict.fromkeys(p.resolve() for p in roots))


def draw_tumor_bounding_box(original_image, predicted_mask):
    import cv2
    import numpy as np

    # Convert image to displayable 8-bit grayscale
    image = np.asarray(original_image)

    if image.dtype != np.uint8:
        image = image.astype(np.float32)
        image = cv2.normalize(
            image, None, 0, 255, cv2.NORM_MINMAX
        ).astype(np.uint8)

    if image.ndim == 2:
        output = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        output = image.copy()

    # Convert predicted mask to binary
    mask = (np.asarray(predicted_mask).squeeze() > 0).astype(np.uint8)

    # Find connected tumor regions
    count, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(mask, connectivity=8)
    )

    # Ignore background (label 0)
    min_area = 20

    for i in range(1, count):
        x = stats[i, cv2.CC_STAT_LEFT]
        y = stats[i, cv2.CC_STAT_TOP]
        w = stats[i, cv2.CC_STAT_WIDTH]
        h = stats[i, cv2.CC_STAT_HEIGHT]
        area = stats[i, cv2.CC_STAT_AREA]

        if area < min_area:
            continue

        # Draw red bounding box
        cv2.rectangle(
            output,
            (x, y),
            (x + w - 1, y + h - 1),
            (0, 0, 255),
            2
        )

        # Add label
        cv2.putText(
            output,
            "Detected Tumor",
            (x, max(y - 8, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 0, 255),
            1,
            cv2.LINE_AA
        )

    return output

def find_breast_xml_annotation(dicom_dataset, uploaded_filename: str):
    """Find the INbreast XML annotation matching the uploaded DICOM case."""
    identifiers = []

    for tag in ("PatientID", "StudyID", "AccessionNumber"):
        value = getattr(dicom_dataset, tag, None)
        identifier = _numeric_identifier(value)
        if identifier and identifier not in identifiers:
            identifiers.append(identifier)

    filename_id = _numeric_identifier(Path(uploaded_filename or "").name)
    if filename_id and filename_id not in identifiers:
        identifiers.append(filename_id)

    if not identifiers:
        return None, None, "The DICOM does not contain a usable Patient ID, and its filename has no numeric case ID."

    xml_files = []
    for folder in _breast_search_roots():
        if not folder.exists():
            continue
        try:
            xml_files.extend(
                p for p in folder.rglob("*")
                if p.is_file() and p.suffix.lower() == ".xml"
            )
        except OSError:
            continue

    # Match the leading numeric ID used by the INbreast filenames.
    for identifier in identifiers:
        matches = [
            p for p in xml_files
            if _numeric_identifier(p.stem) == identifier
        ]
        # Prefer one exact annotation. Multiple files for the same ID are ambiguous.
        if len(matches) == 1:
            return matches[0], identifier, None
        if len(matches) > 1:
            return None, identifier, (
                f"More than one INbreast XML annotation matched case ID {identifier}; "
                "evaluation was skipped to avoid selecting the wrong annotation."
            )

    searched = ", ".join(str(p) for p in _breast_search_roots() if p.exists()) or str(BREAST_GT_ROOT)
    return None, identifiers[0], (
        f"No matching INbreast XML annotation was found for case ID {identifiers[0]}. "
        f"Searched: {searched}"
    )


def extract_inbreast_mass_mask(xml_path: Path, image_shape):
    """Build a full-resolution binary mask from Mass Point_px polygons in an INbreast plist XML."""
    height, width = int(image_shape[0]), int(image_shape[1])
    mask = np.zeros((height, width), dtype=np.uint8)
    root = ET.parse(str(xml_path)).getroot()
    mass_count = 0

    for roi_dict in root.findall(".//dict"):
        children = list(roi_dict)
        roi_data = {}
        index = 0
        while index < len(children) - 1:
            key_element = children[index]
            value_element = children[index + 1]
            if key_element.tag == "key":
                roi_data[key_element.text] = value_element
            index += 2

        name_element = roi_data.get("Name")
        if name_element is None or (name_element.text or "").strip().lower() != "mass":
            continue

        point_element = roi_data.get("Point_px")
        if point_element is None:
            continue

        points = []
        for element in point_element.iter():
            if not element.text:
                continue
            numbers = re.findall(r"[-+]?\d*\.?\d+", element.text)
            if len(numbers) >= 2:
                x = int(round(float(numbers[0])))
                y = int(round(float(numbers[1])))
                x = max(0, min(x, width - 1))
                y = max(0, min(y, height - 1))
                points.append([x, y])

        if len(points) >= 3:
            polygon = np.asarray(points, dtype=np.int32)
            cv2.fillPoly(mask, [polygon], 1)
            mass_count += 1

    if mass_count == 0 or int(mask.sum()) == 0:
        raise ValueError("The matched XML contains no usable Mass ROI polygons.")

    return mask.astype(bool), mass_count


def _strip_nifti_extension(filename: str):
    name = Path(filename or "").name.lower()
    if name.endswith(".nii.gz"):
        return name[:-7]
    if name.endswith(".nii"):
        return name[:-4]
    return Path(name).stem


def _brain_case_key(filename: str):
    """Normalize BraTS sequence filenames to their shared case identifier."""
    stem = _strip_nifti_extension(filename)
    if stem in {"flair", "t1ce", "t1", "t2", "seg"}:
        return ""
    stem = re.sub(r"(?:[_-](?:flair|t1ce|t1|t2|seg))$", "", stem, flags=re.IGNORECASE)
    return stem.strip("_- ")


def _brain_search_roots():
    roots = [
        GROUND_TRUTH_DIR,
        BRAIN_GT_ROOT,
        BASE_DIR / "BraTS2020_TrainingData",
        BASE_DIR / "MICCAI_BraTS2020_TrainingData",
        BASE_DIR / "data" / "brain",
    ]
    return list(dict.fromkeys(p.resolve() for p in roots))


def _segmentation_case_key(path: Path):
    stem = _strip_nifti_extension(path.name)
    if stem.lower() == "seg":
        return path.parent.name.lower()
    return _brain_case_key(path.name)


_BRAIN_SEG_HINTS = ("seg", "mask", "label", "gt", "truth")


def _is_brain_modality_stem(stem: str):
    """True for image sequences (..._flair, _t1ce, _t1, _t2), which are never ground truth."""
    return bool(re.search(r"(?:^|[_\-.])(?:flair|t1ce|t1c|t1gd|t1|t2)$", stem))


def _brain_nifti_files(folder: Path):
    files = []
    try:
        for p in folder.rglob("*"):
            if p.is_file() and p.name.lower().endswith((".nii", ".nii.gz")):
                files.append(p)
    except OSError:
        pass
    return files


def find_brain_segmentation(flair_name: str, t1ce_name: str, t2_name: str):
    """Find the BraTS segmentation NIfTI matching the uploaded sequence filenames."""
    sequence_keys = [
        _brain_case_key(flair_name),
        _brain_case_key(t1ce_name),
        _brain_case_key(t2_name),
    ]
    nonempty = [key for key in sequence_keys if key]
    if nonempty and len(set(nonempty)) != 1:
        return None, None, (
            f"The uploaded FLAIR, T1ce and T2 filenames do not identify "
            f"the same BraTS case: {sequence_keys}."
        )
    case_key = nonempty[0] if nonempty else ""

    # ---- Folder-first lookup --------------------------------------------
    # Uploaded names such as data_001_flair.nii.gz give the case key "data_001".
    # The ground truth lives in a folder with that name (e.g. data_test/brain/data_001/),
    # whatever the segmentation file itself is called.
    if case_key:
        case_folders = []
        for root in _brain_search_roots():
            if not root.exists():
                continue
            if root.name.lower() == case_key:
                case_folders.append(root)
            try:
                case_folders.extend(
                    p for p in root.rglob("*")
                    if p.is_dir() and p.name.lower() == case_key
                )
            except OSError:
                continue
        case_folders = list(dict.fromkeys(p.resolve() for p in case_folders))

        if case_folders:
            in_folder = []
            for case_folder in case_folders:
                in_folder.extend(
                    p for p in _brain_nifti_files(case_folder)
                    if not _is_brain_modality_stem(_strip_nifti_extension(p.name))
                )
            in_folder = list(dict.fromkeys(p.resolve() for p in in_folder))

            hinted = [
                p for p in in_folder
                if any(h in _strip_nifti_extension(p.name) for h in _BRAIN_SEG_HINTS)
            ]
            pick = hinted or in_folder

            if len(pick) == 1:
                return pick[0], case_key, None
            if len(pick) > 1:
                return None, case_key, (
                    f"Several possible segmentation files in {case_folders[0]}: "
                    + ", ".join(p.name for p in pick)
                    + ". Keep only one, or name it with 'seg'."
                )

            all_files = [p.name for c in case_folders for p in _brain_nifti_files(c)]
            return None, case_key, (
                f"Folder {case_folders[0]} was found but holds no segmentation NIfTI "
                f"(only FLAIR/T1/T1ce/T2 files). NIfTI files there: {all_files or 'none'}."
            )

    candidates = []
    for folder in _brain_search_roots():
        if not folder.exists():
            continue
        try:
            for path in folder.rglob("*"):
                if not path.is_file():
                    continue
                lower = path.name.lower()
                if not (lower.endswith(".nii") or lower.endswith(".nii.gz")):
                    continue
                stem = _strip_nifti_extension(path.name)
                if stem == "seg" or re.search(r"(?:[_-]seg)$", stem):
                    candidates.append(path)
        except OSError:
            continue

    # Remove duplicates caused by overlapping search roots.
    candidates = list(dict.fromkeys(p.resolve() for p in candidates))
    if case_key:
        matches = [p for p in candidates if _segmentation_case_key(p) == case_key]
    else:
        matches = candidates if len(candidates) == 1 else []

    if len(matches) == 1:
        return matches[0], case_key or _segmentation_case_key(matches[0]), None
    if len(matches) > 1:
        return None, case_key, (
            f"Multiple BraTS segmentation files matched case {case_key}; "
            "evaluation was skipped to avoid selecting the wrong volume."
        )

    searched = ", ".join(str(p) for p in _brain_search_roots() if p.exists()) or str(BRAIN_GT_ROOT)
    detail = f" for case {case_key}" if case_key else " (the uploaded filenames do not contain a case ID)"
    return None, case_key or None, (
        f"No matching BraTS segmentation NIfTI was found{detail}. Searched: {searched}"
    )


def read_nifti_path(path: Path):
    """Read a dataset-side NIfTI ground-truth volume."""
    image = nib.load(str(path))
    array = np.asarray(image.dataobj, dtype=np.float32)
    if array.ndim == 4 and array.shape[3] == 1:
        array = array[..., 0]
    if array.ndim != 3:
        raise ValueError(f"Ground-truth NIfTI must be 3D; received shape {array.shape}.")
    return np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0)


def align_ground_truth_mask(mask: np.ndarray, target_shape):
    """Nearest-neighbour alignment; preserves discrete mask labels."""
    target_height, target_width = target_shape
    resized = cv2.resize(
        mask.astype(np.uint8),
        (int(target_width), int(target_height)),
        interpolation=cv2.INTER_NEAREST,
    )
    return resized > 0


def unavailable_evaluation(reason: str):
    return {
        "available": False,
        "metrics": None,
        "reason": reason,
        "message": "Evaluation metrics are shown only when a matching dataset annotation is found and validated.",
    }


def ground_truth_summary():
    """Report what the ground-truth folder currently contains."""
    xml_count = 0
    seg_count = 0
    seen = set()
    for folder in _breast_search_roots() + _brain_search_roots():
        if not folder.exists() or folder in seen:
            continue
        seen.add(folder)
        try:
            for path in folder.rglob("*"):
                if not path.is_file():
                    continue
                lower = path.name.lower()
                if lower.endswith(".xml"):
                    xml_count += 1
                elif lower.endswith((".nii", ".nii.gz")):
                    stem = _strip_nifti_extension(path.name)
                    if stem == "seg" or re.search(r"(?:[_-]seg)$", stem):
                        seg_count += 1
        except OSError:
            continue
    return {
        "folder": str(GROUND_TRUTH_DIR),
        "exists": GROUND_TRUTH_DIR.exists(),
        "breast_xml_files": xml_count,
        "brain_segmentation_files": seg_count,
    }


def overlay_png(gray: np.ndarray, mask: np.ndarray):

    lo, hi = np.percentile(gray, [1, 99])

    g = ((gray - lo) / (hi - lo + 1e-8)).clip(0, 1)

    rgb = np.stack([g, g, g], axis=-1)

    rgb[mask.astype(bool)] = (
        0.5 * rgb[mask.astype(bool)]
        + 0.5 * np.array([1.0, 0.1, 0.1])
    )

    return png_data_url((rgb * 255).astype(np.uint8))


# ============================================================
# 8. PDC FEATURE VISUALIZATION
# ============================================================

def pdc_feature_png(feature: torch.Tensor):
    """
    Creates a spatial activation image from an actual PDC output.
    Input: [B, C, H, W]. The channel-wise mean absolute activation
    is used for the branch/combined/fused feature summary.
    """

    if not torch.is_tensor(feature) or feature.ndim != 4:
        raise ValueError("Expected PDC feature tensor with shape [B,C,H,W].")

    spatial = feature[0].detach().float().abs().mean(dim=0).cpu().numpy()
    spatial = np.nan_to_num(spatial)

    lo = float(spatial.min())
    hi = float(spatial.max())

    normalized = (spatial - lo) / (hi - lo + 1e-8)

    enlarged = cv2.resize(
        normalized.astype(np.float32),
        (256, 256),
        interpolation=cv2.INTER_NEAREST
    )

    colored = cv2.applyColorMap(
        (enlarged * 255).astype(np.uint8),
        cv2.COLORMAP_JET
    )

    colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)

    return png_data_url(colored)


# ============================================================
# 9. CAPTURE ACTUAL SEQUENTIAL CONVOLUTION INPUTS
# ============================================================

def capture_pdc_convolution_inputs(model, input_tensor):
    """
    Captures the actual input entering each Conv2d layer inside each PDC branch.

    Branch 1: Conv 1 input
    Branch 2: Conv 1 and Conv 2 inputs
    Branch 3: Conv 1, Conv 2 and Conv 3 inputs

    Later convolution inputs are captured after the preceding
    Conv + BatchNorm + ReLU operations. This is not a visualization
    of branch outputs.
    """

    captured_inputs = {"branch1": [], "branch2": [], "branch3": []}

    branches = {
        "branch1": model.pdc.branch1,
        "branch2": model.pdc.branch2,
        "branch3": model.pdc.branch3
    }

    hook_handles = []

    def make_hook(branch_name):

        def hook(module, inputs):
            captured_inputs[branch_name].append(
                inputs[0].detach().clone().cpu()
            )

        return hook

    try:

        for branch_name, branch in branches.items():

            conv_layers = [
                module for module in branch.modules()
                if isinstance(module, nn.Conv2d)
            ]

            for conv_layer in conv_layers:
                handle = conv_layer.register_forward_pre_hook(
                    make_hook(branch_name)
                )
                hook_handles.append(handle)

        # Actual model forward pass; the hooks capture inputs while PDC executes.
        with torch.no_grad():
            logits, pdc_features = model.forward_with_pdc(input_tensor)

    finally:

        for handle in hook_handles:
            handle.remove()

    expected_counts = {"branch1": 1, "branch2": 2, "branch3": 3}

    for branch_name, expected in expected_counts.items():

        actual = len(captured_inputs[branch_name])

        if actual != expected:
            raise RuntimeError(
                f"{branch_name}: expected {expected} "
                f"convolution inputs but captured {actual}. "
                "Check the AdaptivePDC architecture."
            )

    return logits, pdc_features, captured_inputs


# ============================================================
# 10. DRAW ACTUAL CONVOLUTION SAMPLING VISUALIZATION
# ============================================================

def normalize_feature_map(feature_tensor, mean_over_channels=False):
    """
    Turns an actual feature tensor into one 2D map, normalized only for display.
    This does not modify the tensor used by the model.

    mean_over_channels=True : mean absolute activation across ALL channels.
    mean_over_channels=False: the single channel PDC_VISUALIZATION_CHANNEL.
    """

    if feature_tensor.ndim != 4:
        raise ValueError("Expected feature tensor [B,C,H,W].")

    if mean_over_channels:
        feature_map = (
            feature_tensor[0].detach().float().abs().mean(dim=0).cpu().numpy()
        )
    else:
        channel = PDC_VISUALIZATION_CHANNEL

        if channel >= feature_tensor.shape[1]:
            raise ValueError(f"Channel {channel} is unavailable.")

        feature_map = feature_tensor[0, channel].detach().float().cpu().numpy()

    feature_map = np.nan_to_num(feature_map)

    lo = float(feature_map.min())
    hi = float(feature_map.max())

    return (feature_map - lo) / (hi - lo + 1e-8)


def draw_sampling_visualization(feature_tensor, dilation, cmap="gray",
                                mean_over_channels=False):
    """
    Creates an image containing:
        Black/gray/white: actual feature activation values.
        Blue:   positions sampled by the 3x3 dilated kernel.
        Yellow: feature-map cell boundaries.
        Red X:  kernel center.
    Returns a base64 PNG data URL.
    """

    feature_map = normalize_feature_map(
        feature_tensor, mean_over_channels=mean_over_channels
    )

    height, width = feature_map.shape

    display_size = PDC_DISPLAY_SIZE

    cell_width = display_size / width
    cell_height = display_size / height

    # 1. Grayscale or optional heatmap background
    image_array = (feature_map * 255).astype(np.uint8)

    if cmap == "gray":

        background = Image.fromarray(image_array).convert("RGB")

    elif cmap == "heatmap":

        colored = cv2.applyColorMap(image_array, cv2.COLORMAP_TURBO)
        colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
        background = Image.fromarray(colored)

    else:
        raise ValueError(f"Unsupported visualization mode: {cmap}")

    background = background.resize(
        (display_size, display_size),
        Image.Resampling.NEAREST
    )

    draw = ImageDraw.Draw(background)

    # 2. Kernel center
    center_y = height // 2
    center_x = width // 2

    # 3. Blue 3x3 dilated sampling positions
    for ky in range(3):
        for kx in range(3):

            y = center_y + (ky - 1) * dilation
            x = center_x + (kx - 1) * dilation

            if 0 <= y < height and 0 <= x < width:

                left = int(x * cell_width)
                top = int(y * cell_height)
                right = int((x + 1) * cell_width)
                bottom = int((y + 1) * cell_height)

                draw.rectangle(
                    [left, top, right - 1, bottom - 1],
                    fill=SAMPLE_COLOR,
                    outline=GRID_COLOR,
                    width=2
                )

    # 4. Yellow feature-map grid boundaries
    for x in range(width + 1):
        position = int(x * cell_width)
        draw.line(
            [(position, 0), (position, display_size)],
            fill=GRID_COLOR,
            width=2
        )

    for y in range(height + 1):
        position = int(y * cell_height)
        draw.line(
            [(0, position), (display_size, position)],
            fill=GRID_COLOR,
            width=2
        )

    # 5. Red X at kernel center
    center_pixel_x = int((center_x + 0.5) * cell_width)
    center_pixel_y = int((center_y + 0.5) * cell_height)

    radius = 9

    draw.line(
        [
            (center_pixel_x - radius, center_pixel_y - radius),
            (center_pixel_x + radius, center_pixel_y + radius)
        ],
        fill=CENTER_COLOR,
        width=4
    )

    draw.line(
        [
            (center_pixel_x - radius, center_pixel_y + radius),
            (center_pixel_x + radius, center_pixel_y - radius)
        ],
        fill=CENTER_COLOR,
        width=4
    )

    return png_data_url(np.array(background))


# ============================================================
# 11. BUILD CONVOLUTION ANALYSIS RESPONSE
# ============================================================

def build_convolution_analysis(captured_inputs, mean_over_channels=False):
    """
    Creates six panels from the actual inputs entering the sequential
    PDC convolutions. Every panel contains the grayscale and heatmap
    visualizations, dilation rate, convolution number, feature shape
    and sampling coordinates.
    """

    dilation_information = {
        "branch1": [1],
        "branch2": [1, 2],
        "branch3": [1, 2, 3]
    }

    result = {}

    for branch_name, dilations in dilation_information.items():

        result[branch_name] = []

        for index, dilation in enumerate(dilations):

            feature_tensor = captured_inputs[branch_name][index]

            grayscale_image = draw_sampling_visualization(
                feature_tensor, dilation, cmap="gray",
                mean_over_channels=mean_over_channels
            )

            heatmap_image = draw_sampling_visualization(
                feature_tensor, dilation, cmap="heatmap",
                mean_over_channels=mean_over_channels
            )

            height = int(feature_tensor.shape[-2])
            width = int(feature_tensor.shape[-1])

            center_y = height // 2
            center_x = width // 2

            sampling_positions = []

            for ky in range(3):
                for kx in range(3):

                    y = center_y + (ky - 1) * dilation
                    x = center_x + (kx - 1) * dilation

                    sampling_positions.append({
                        "row": y,
                        "column": x,
                        "inside_feature_map": (0 <= y < height and 0 <= x < width)
                    })

            result[branch_name].append({
                "title": f"{branch_name.upper()} - Convolution {index + 1}",
                "branch": branch_name,
                "convolution_number": index + 1,
                "dilation": dilation,
                "kernel_size": "3x3",
                "effective_kernel_size": 3 + 2 * (dilation - 1),
                "feature_shape": list(feature_tensor.shape),
                "feature_channel": (
                    None if mean_over_channels else PDC_VISUALIZATION_CHANNEL
                ),
                "feature_summary": (
                    "mean absolute activation across all channels"
                    if mean_over_channels
                    else f"channel {PDC_VISUALIZATION_CHANNEL}"
                ),
                "grayscale_image": grayscale_image,
                "heatmap_image": heatmap_image,
                "sampling_positions": sampling_positions
            })

    return result


# ============================================================
# 12. BUILD PDC OUTPUT ANALYSIS
# ============================================================

def build_pdc_response(pdc_features):

    descriptions = {
        "branch1": {
            "title": "Branch 1",
            "dilations": "1",
            "description": "One 3x3 convolution with dilation rate 1."
        },
        "branch2": {
            "title": "Branch 2",
            "dilations": "1 -> 2",
            "description": (
                "Two sequential 3x3 convolutions "
                "with dilation rates 1 and 2."
            )
        },
        "branch3": {
            "title": "Branch 3",
            "dilations": "1 -> 2 -> 3",
            "description": (
                "Three sequential 3x3 convolutions "
                "with dilation rates 1, 2 and 3."
            )
        },
        "combined": {
            "title": "Combined Feature Map",
            "dilations": "Element-wise sum",
            "description": (
                "Element-wise addition of Branch 1, "
                "Branch 2 and Branch 3."
            )
        },
        "fused": {
            "title": "Fused Feature Map",
            "dilations": "1x1 convolution",
            "description": "Combined feature map after the fusion layer."
        }
    }

    result = {}

    for key in ("branch1", "branch2", "branch3", "combined", "fused"):

        feature = pdc_features[key]

        result[key] = {
            **descriptions[key],
            "image": pdc_feature_png(feature),
            "feature_shape": list(feature.shape),
            "mean_absolute_activation": float(
                feature.detach().abs().mean().item()
            )
        }

    return result


# ============================================================
# 13. MODEL PREDICTION
# ============================================================

@torch.no_grad()
def predict_masks(model, batch: np.ndarray):

    x = torch.from_numpy(batch.astype(np.float32)).to(DEVICE)

    logits = model(x)

    probabilities = torch.sigmoid(logits)

    return (probabilities[:, 0] > 0.5).cpu().numpy()


@torch.no_grad()
def predict_basic_cnn(input_array: np.ndarray, out_shape):
    """
    Runs the Basic CNN on one image [1,C,H,W].
    Returns (mask, note). A failure never breaks the other models; it is reported in `note`.
    """
    entry = seg_models.get("basic_cnn")
    if entry is None:
        return None, "Basic CNN not loaded: " + str(checkpoint_errors.get("basic_cnn"))

    try:
        x = torch.from_numpy(input_array.astype(np.float32)).to(DEVICE)
        out = entry["model"](x)
        if isinstance(out, (tuple, list)):
            out = out[0]

        if out.ndim != 4:
            return None, (
                f"Basic CNN output has shape {tuple(out.shape)}; "
                "a [B, C, H, W] segmentation output is required."
            )

        if out.shape[1] == 1:
            mask = (torch.sigmoid(out)[0, 0] > 0.5).cpu().numpy()
        else:
            mask = (out.argmax(dim=1)[0] > 0).cpu().numpy()

        if mask.shape != tuple(out_shape):
            mask = cv2.resize(
                mask.astype(np.uint8),
                (int(out_shape[1]), int(out_shape[0])),
                interpolation=cv2.INTER_NEAREST
            ) > 0

        return mask, None

    except Exception as exc:
        return None, f"Basic CNN could not run on this input: {exc}"


# ============================================================
# 14. BRAIN SEGMENTATION
# ============================================================

def segment_brain(flair, t1ce, t2, include_pdc: bool = True):

    entry = seg_models.get("brain")

    if entry is None:
        raise HTTPException(
            503,
            "Brain PDC model unavailable: " + str(checkpoint_errors.get("brain"))
        )

    if not (flair.shape == t1ce.shape == t2.shape):
        raise HTTPException(
            400,
            "FLAIR, T1ce and T2 must have identical dimensions."
        )

    # KEEP THE ORIGINAL WORKING PREPROCESSING UNCHANGED.
    flair = zscore_volume(flair)
    t1ce = zscore_volume(t1ce)
    t2 = zscore_volume(t2)

    depth = flair.shape[2]

    # KEEP THE ORIGINAL WORKING SLICE-SELECTION RULE UNCHANGED.
    candidates = [
        z for z in range(depth)
        if (flair[:, :, z] != flair[:, :, z].min()).sum() > 500
    ] or list(range(depth))

    best = {
        "z": candidates[len(candidates) // 2],
        "area": -1,
        "mask": None,
        "img": None
    }

    batch_size = 16

    for i in range(0, len(candidates), batch_size):

        zs = candidates[i:i + batch_size]

        slices = [make_brain_slice(flair, t1ce, t2, z) for z in zs]

        batch = np.stack(
            [s.transpose(2, 0, 1) for s in slices]
        ).astype(np.float32)

        masks = predict_masks(entry["model"], batch)

        for z, s, m in zip(zs, slices, masks):

            area = int(m.sum())

            if area > best["area"]:
                best = {
                    "z": z,
                    "area": area,
                    "mask": m,
                    # Preserve the exact original display channel.
                    "img": s[:, :, 0]
                }

    selected_slice = make_brain_slice(flair, t1ce, t2, best["z"])

    input_array = selected_slice.transpose(2, 0, 1)[None].astype(np.float32)

    # Basic CNN ("Normal" view) on the same selected slice.
    cnn_mask, cnn_note = predict_basic_cnn(input_array, (BRAIN_SIZE, BRAIN_SIZE))

    # PDC brain model ("Segmentation" view): optional feature-map analysis.
    pdc_analysis = {}
    convolution_analysis = {}

    if include_pdc:
        input_tensor = torch.from_numpy(input_array).to(DEVICE)

        logits, pdc_features, captured_inputs = capture_pdc_convolution_inputs(
            entry["model"],
            input_tensor
        )

        # Same 0.5 threshold used by predict_masks().
        pdc_mask = (torch.sigmoid(logits)[0, 0] > 0.5).cpu().numpy()

        pdc_analysis = build_pdc_response(pdc_features)
        convolution_analysis = build_convolution_analysis(captured_inputs)
    else:
        pdc_mask = predict_masks(entry["model"], input_array)[0]

    return {
        "z": best["z"],
        "area": int(pdc_mask.sum()),
        "mask": pdc_mask,
        "primary_mask": pdc_mask,
        "normal_mask": cnn_mask,
        "normal_note": cnn_note,
        "img": best["img"],
        "pdc_analysis": pdc_analysis,
        "convolution_analysis": convolution_analysis
    }


# ============================================================
# 15. BREAST SEGMENTATION + PDC ANALYSIS
# ============================================================

@torch.no_grad()
def segment_breast(array, include_pdc: bool = True):
    """
    Runs all breast models on the same preprocessed image:
      * Segmentation view -> plain U-Net++ checkpoint (as before)
      * Patching view     -> U-Net++ + PDC checkpoint (also gives the PDC analysis visuals)
      * Normal view       -> Basic CNN checkpoint
    """
    seg_entry = seg_models.get("breast")
    pdc_entry = seg_models.get("breast_pdc_analysis")

    if seg_entry is None and pdc_entry is None:
        raise HTTPException(
            503,
            "Breast models unavailable. U-Net++: " + str(checkpoint_errors.get("breast"))
            + " | PDC: " + str(checkpoint_errors.get("breast_pdc_analysis"))
        )

    img = preprocess_breast(array)
    batch = img[None, None].astype(np.float32)
    x = torch.from_numpy(batch).to(DEVICE)

    seg_mask = None
    if seg_entry is not None:
        logits = seg_entry["model"](x)
        seg_mask = (torch.sigmoid(logits)[0, 0] > 0.5).cpu().numpy()
        print_breast_measurements(calculate_breast_measurements(seg_mask))

    pdc_mask = None
    pdc_analysis = {}
    convolution_analysis = {}

    if pdc_entry is not None:
        if include_pdc:
            logits, pdc_features, captured_inputs = capture_pdc_convolution_inputs(
                pdc_entry["model"], x
            )
            pdc_analysis = build_pdc_response(pdc_features)
            convolution_analysis = build_convolution_analysis(
                captured_inputs, mean_over_channels=True
            )
        else:
            logits = pdc_entry["model"](x)
        pdc_mask = (torch.sigmoid(logits)[0, 0] > 0.5).cpu().numpy()

    cnn_mask, cnn_note = predict_basic_cnn(batch, (BREAST_SIZE, BREAST_SIZE))

    return img, seg_mask, pdc_mask, cnn_mask, cnn_note, pdc_analysis, convolution_analysis


def build_model_entry(label, img, mask, gt_mask, gt_error):
    """One model's images + evaluation against the (shared) ground-truth mask."""
    if gt_mask is not None:
        evaluation = binary_evaluation(mask, gt_mask)
    else:
        evaluation = unavailable_evaluation(gt_error)

    return {
        "label": label,
        "area": int(mask.sum()),
        "segmented_image": mask_png(mask),
        "mapped_image": overlay_png(img, mask),
        "evaluation_study": evaluation,
    }

def draw_tumor_bounding_box(original_image, predicted_mask):
    import cv2
    import numpy as np

    image = np.asarray(original_image)

    # Convert original image to 8-bit
    if image.dtype != np.uint8:
        image = image.astype(np.float32)
        image = cv2.normalize(
            image, None, 0, 255, cv2.NORM_MINMAX
        ).astype(np.uint8)

    # Convert grayscale image to color
    if image.ndim == 2:
        output = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        output = image.copy()

    # Convert predicted mask to binary
    mask = (
        np.asarray(predicted_mask).squeeze() > 0
    ).astype(np.uint8)

    # Find connected regions
    count, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            mask, connectivity=8
        )
    )

    min_area = 20

    for i in range(1, count):
        x = stats[i, cv2.CC_STAT_LEFT]
        y = stats[i, cv2.CC_STAT_TOP]
        w = stats[i, cv2.CC_STAT_WIDTH]
        h = stats[i, cv2.CC_STAT_HEIGHT]
        area = stats[i, cv2.CC_STAT_AREA]

        if area < min_area:
            continue

        # Draw red bounding box
        cv2.rectangle(
            output,
            (x, y),
            (x + w - 1, y + h - 1),
            (0, 0, 255),
            2
        )

        cv2.putText(
            output,
            "Detected Tumor",
            (x, max(y - 8, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 0, 255),
            1,
            cv2.LINE_AA
        )

    return output

def color_image_png(image):
    import cv2
    import numpy as np
    import base64

    success, encoded = cv2.imencode(
        ".png",
        np.asarray(image)
    )

    if not success:
        raise ValueError("Could not encode bounding-box image.")

    return (
        "data:image/png;base64,"
        + base64.b64encode(encoded.tobytes()).decode("utf-8")
    )


# ============================================================
# 16. SEGMENTATION API
# ============================================================

@app.post("/api/v1/segment")
async def segment(
    file: Optional[UploadFile] = File(None),
    flair: Optional[UploadFile] = File(None),
    t1ce: Optional[UploadFile] = File(None),
    t2: Optional[UploadFile] = File(None),
    include_pdc: bool = Query(True)
):

    brain_parts = [flair, t1ce, t2]

    has_brain = any(p is not None for p in brain_parts)

    try:

        # ====================================================
        # BRAIN MRI
        # ====================================================

        if has_brain:

            if file is not None:
                raise HTTPException(
                    400,
                    "Send either one DICOM or three MRI files, not both."
                )

            if not all(p is not None for p in brain_parts):
                raise HTTPException(
                    400,
                    "Brain analysis requires FLAIR, T1ce and T2."
                )

            vols = {}

            for label, part in (("FLAIR", flair), ("T1ce", t1ce), ("T2", t2)):

                name = (part.filename or "").lower()

                if not name.endswith((".nii", ".nii.gz")):
                    raise HTTPException(
                        400,
                        f"{label}: upload a .nii or .nii.gz file."
                    )

                content = await read_upload(part, label)

                vols[label] = read_nifti(content, name, label)

            best = segment_brain(
                vols["FLAIR"], vols["T1ce"], vols["T2"],
                include_pdc=include_pdc
            )

            primary_mask = best["primary_mask"]

            gt_mask = None
            gt_error = None
            ground_truth_image = None
            ground_truth_source = None

            gt_path, gt_case_id, gt_lookup_error = find_brain_segmentation(
                flair.filename or "",
                t1ce.filename or "",
                t2.filename or ""
            )

            if gt_path is not None:
                try:
                    gt_volume = read_nifti_path(gt_path)
                    if gt_volume.shape != vols["FLAIR"].shape:
                        raise ValueError(
                            f"Matched BraTS segmentation shape {gt_volume.shape} "
                            f"does not match uploaded MRI shape {vols['FLAIR'].shape}."
                        )
                    # BraTS labels 1, 2 and 4 are all treated as foreground tumor.
                    gt_slice = gt_volume[:, :, best["z"]] > 0
                    gt_mask = align_ground_truth_mask(gt_slice, primary_mask.shape)
                    ground_truth_image = mask_png(gt_mask)
                    ground_truth_source = f"BraTS segmentation: {gt_path.name} (case {gt_case_id})"
                except Exception as gt_exc:
                    gt_error = (
                        f"A candidate BraTS annotation was found ({gt_path.name}) "
                        f"but could not be validated: {gt_exc}"
                    )
            else:
                gt_error = gt_lookup_error

            models = {"normal": None, "segmentation": None, "patching": None}
            model_notes = {}

            if best["normal_mask"] is not None:
                models["normal"] = build_model_entry(
                    "Basic CNN", best["img"], best["normal_mask"], gt_mask, gt_error
                )
            else:
                model_notes["normal"] = best["normal_note"]

            # Only one brain checkpoint exists (U-Net++ + PDC), so the
            # Segmentation and Patching views share its prediction.
            pdc_label = "UNet++ ResNet34 + AdaptivePDC"
            models["segmentation"] = build_model_entry(
                pdc_label, best["img"], best["mask"], gt_mask, gt_error
            )
            models["patching"] = build_model_entry(
                pdc_label, best["img"], best["mask"], gt_mask, gt_error
            )

            evaluation_study = models["segmentation"]["evaluation_study"]

            return {

                "success": True,

                "prompt": "Start the brain tumor segmentation",

                "modality": "Brain MRI (FLAIR + T1ce + T2)",

                "segmentation_model": "UNet++ ResNet34 + AdaptivePDC (BraTS2020)",

                "original_image": grayscale_png(best["img"]),

                "segmented_image": mask_png(primary_mask),

                "mapped_image": overlay_png(best["img"], primary_mask),

                "prediction_image": overlay_png(best["img"], primary_mask),

                "models": models,
                "model_notes": model_notes,

                "slice_index": best["z"],

                "pdc_analysis": best["pdc_analysis"],

                "convolution_analysis": best["convolution_analysis"],

                "evaluation_study": evaluation_study,
                "ground_truth_image": ground_truth_image,
                "ground_truth_source": ground_truth_source,

                "message": (
                    f"Axial slice {best['z']} had the "
                    f"largest predicted area "
                    f"({best['area']} px at "
                    f"{BRAIN_SIZE}x{BRAIN_SIZE}). "
                    "Research use only, not for clinical diagnosis."
                )
            }

        # ====================================================
        # BREAST DICOM
        # ====================================================

        if file is None:
            raise HTTPException(
                400,
                "Upload one DICOM file or three MRI files."
            )

        name = (file.filename or "").lower()

        if not name.endswith(".dcm"):
            raise HTTPException(
                400,
                "For breast analysis, upload one .dcm mammogram."
            )

        content = await read_upload(file, "DICOM")

        array, photometric = read_dicom(content)

        (
            img, seg_mask, pdc_mask, cnn_mask, cnn_note,
            pdc_analysis, convolution_analysis
        ) = segment_breast(array, include_pdc=include_pdc)
        mask = seg_mask if seg_mask is not None else pdc_mask

        note = ""

        if photometric == "MONOCHROME1":
            note = (
                " Warning: MONOCHROME1 polarity may affect "
                "prediction reliability."
            )

        overlay = overlay_png(img, mask)
        

        gt_mask = None
        gt_error = None
        ground_truth_image = None
        ground_truth_source = None

        # Read DICOM identifiers for automatic XML matching. No extra upload is required.
        dicom_dataset = pydicom.dcmread(io.BytesIO(content), force=False)
        xml_path, breast_case_id, gt_lookup_error = find_breast_xml_annotation(
            dicom_dataset,
            file.filename or ""
        )

        if xml_path is not None:
            try:
                full_gt_mask, mass_roi_count = extract_inbreast_mass_mask(
                    xml_path,
                    array.shape
                )
                # Prediction and evaluation are both performed at 256 x 256.
                gt_mask = align_ground_truth_mask(full_gt_mask, mask.shape)
                ground_truth_image = mask_png(gt_mask)
                ground_truth_source = (
                    f"INbreast XML: {xml_path.name} (case {breast_case_id}; "
                    f"{mass_roi_count} Mass ROI polygon(s))"
                )
            except Exception as gt_exc:
                gt_error = (
                    f"A matching INbreast XML file was found ({xml_path.name}) "
                    f"but its Mass annotation could not be validated: {gt_exc}"
                )
        else:
            gt_error = gt_lookup_error

        models = {"normal": None, "segmentation": None, "patching": None}
        model_notes = {}

        if cnn_mask is not None:
            models["normal"] = build_model_entry(
                "Basic CNN", img, cnn_mask, gt_mask, gt_error
            )
        else:
            model_notes["normal"] = cnn_note

        if seg_mask is not None:
            models["segmentation"] = build_model_entry(
                "UNet++ ResNet34", img, seg_mask, gt_mask, gt_error
            )
        else:
            model_notes["segmentation"] = (
                "Breast U-Net++ checkpoint not loaded: "
                + str(checkpoint_errors.get("breast"))
            )

        if pdc_mask is not None:
            models["patching"] = build_model_entry(
                "UNet++ ResNet34 + AdaptivePDC", img, pdc_mask, gt_mask, gt_error
            )
        else:
            model_notes["patching"] = (
                "PDC breast checkpoint not loaded: "
                + str(checkpoint_errors.get("breast_pdc_analysis"))
            )

        evaluation_study = (
            models["segmentation"] or models["patching"] or models["normal"]
        )["evaluation_study"]
        overlay = overlay_png(img, mask)

        boxed_image = draw_tumor_bounding_box(
        img,
        mask
        )

        return {

            "success": True,

            "prompt": "Start the breast tumor segmentation",

            "modality": "Mammogram (DICOM)",

            "segmentation_model": "UNet++ ResNet34 (INbreast); PDC and Basic CNN also evaluated",

            "models": models,
            "model_notes": model_notes,

            "original_image": grayscale_png(img),

            "segmented_image": mask_png(mask),

            "mapped_image": overlay,

            "prediction_image": color_image_png(boxed_image),

            "pdc_analysis": pdc_analysis,

            "convolution_analysis": convolution_analysis,

            "evaluation_study": evaluation_study,
            "ground_truth_image": ground_truth_image,
            "ground_truth_source": ground_truth_source,

            "message": (
                f"Predicted mask area: {int(mask.sum())} pixels "
                f"at {BREAST_SIZE}x{BREAST_SIZE}. "
                "Research use only, not for clinical diagnosis."
                + note
            )
        }

    except HTTPException:
        raise

    except Exception as exc:

        print("IMAGE PROCESSING ERROR:")
        traceback.print_exc()

        raise HTTPException(
            400,
            f"Could not process scan: {exc}"
        ) from exc


# ============================================================
# 16b. FRONTEND FILES (must stay LAST so API routes win)
# ============================================================

@app.get("/{path:path}", include_in_schema=False)
async def serve_frontend(path: str):

    key = path.strip("/")
    name = FRONTEND_PAGES.get(key.lower(), key)

    file_path = find_frontend_file(name)

    if file_path is None:
        if key == "":
            return HTMLResponse(
                "<h2>OncoFusion API is running</h2>"
                "<p>index.html was not found. Put the frontend files in a "
                "<code>frontend</code> folder next to main.py.</p>"
                '<p><a href="/docs">API docs</a></p>'
            )
        raise HTTPException(404, "Not found")

    return FileResponse(str(file_path))


# ============================================================
# 17. RUN APPLICATION
# ============================================================

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8000,
        reload=False
    )