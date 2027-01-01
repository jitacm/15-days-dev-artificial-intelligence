"""Shared RGB decoding and deterministic resizing for training and inference."""
from PIL import Image, ImageOps
import numpy as np

def read(source):
    with Image.open(source) as im:
        if im.width * im.height > 16_000_000:
            raise ValueError("Choose an image below 16 megapixels.")
        return ImageOps.exif_transpose(im).convert("RGB")

def resize(im):
    return np.asarray(im.convert("RGB").resize((32, 32), Image.Resampling.BOX), dtype=np.uint8)

def normalize(x):
    x = np.asarray(x)
    if x.shape[-3:] != (32, 32, 3) or x.dtype != np.uint8:
        raise ValueError("Expected RGB uint8 images at 32 × 32 × 3")
    return x.astype(np.float32) / 255.0
