# src/helpers.py
import cv2
import numpy as np
from PIL import Image
from src.config import IMAGE_SIZE # ADDED IMPORT for config

def preprocess_image(img_path_or_bytes, img_size=IMAGE_SIZE[0]): # FIXED: Use config value
    """
    Read from a filename or raw bytes (if bytes: pass as bytes object) and return a numpy
    array shaped (1, img_size, img_size) with float32 values in [0,1]. This matches
    torchvision.ToTensor() style single-channel input.
    """
    # Support either path or bytes
    if isinstance(img_path_or_bytes, (bytes, bytearray)):
        img_array = cv2.imdecode(np.frombuffer(img_path_or_bytes, np.uint8), cv2.IMREAD_GRAYSCALE)
    else:
        img_array = cv2.imread(img_path_or_bytes, cv2.IMREAD_GRAYSCALE)

    if img_array is None:
        raise ValueError(f"Cannot load image {img_path_or_bytes}")

    img_array = cv2.equalizeHist(img_array)
    img_array = cv2.resize(img_array, (img_size, img_size))
    img_array = img_array.astype('float32') / 255.0
    img_array = np.expand_dims(img_array, axis=0)  # (1, H, W)

    return img_array


def kmeans_segmentation(img_path, n_clusters=3):
    with open(img_path, "rb") as f:
        img_bytes = f.read()
    img = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image for K-Means")
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pixel_values = img_rgb.reshape((-1, 3)).astype(np.float32)

    # cv2.kmeans expects specific signature; using OpenCV's kmeans
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
    _, labels, centers = cv2.kmeans(pixel_values, n_clusters, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)

    centers = np.uint8(centers)
    segmented = centers[labels.flatten()]
    segmented = segmented.reshape(img_rgb.shape)
    return img_rgb, segmented


def save_segmentation_overlay(image_path, mask, output_path):
    """Blend a binary model mask with the source image at its original size."""
    image = Image.open(image_path).convert("RGB")
    mask = np.asarray(mask)
    if mask.shape != (image.height, image.width):
        raise ValueError("Segmentation mask is not aligned with the original image")

    base = np.asarray(image).astype(np.float32)
    tumor_pixels = mask > 0
    overlay = base.copy()
    red = np.array([255.0, 40.0, 40.0], dtype=np.float32)
    overlay[tumor_pixels] = 0.55 * base[tumor_pixels] + 0.45 * red
    Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8)).save(output_path)


def apply_hist_equalization(img_path):
    img = Image.open(img_path).convert('L')  # Grayscale
    img_array = np.array(img).astype(np.uint8)
    img_eq = cv2.equalizeHist(img_array)
    return img_array, img_eq
