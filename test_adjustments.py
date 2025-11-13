import numpy as np
from PIL import Image
import cv2

def pil_to_cv(img: Image.Image):
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

def cv_to_pil(arr):
    return Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))

def apply_underwater_d_mode(
    img: Image.Image,
    depth_level: float = 10.0,
    red_restore: float = 1.0,
    blue_green_balance: float = 0.0,
):
    arr = np.array(img).astype(np.float32) / 255.0
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]

    depth_factor = np.clip(depth_level / 30.0, 0, 1)

    r = r + depth_factor * 0.5 * red_restore
    g = g - depth_factor * 0.15
    b = b - depth_factor * 0.10

    g = g + blue_green_balance * 0.08
    b = b - blue_green_balance * 0.05

    arr2 = np.stack([r, g, b], axis=-1)
    arr2 = np.clip(arr2, 0, 1)

    mean_luma = arr2.mean(axis=-1, keepdims=True)
    vib_factor = 1.15
    arr2 = mean_luma + (arr2 - mean_luma) * vib_factor

    arr2 = (arr2 - 0.5) * 1.08 + 0.5
    arr2 = np.clip(arr2, 0, 1)

    return Image.fromarray((arr2 * 255).astype(np.uint8))
