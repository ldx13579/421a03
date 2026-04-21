import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGES_DIR = os.path.join(BASE_DIR, "images")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

SUPPORTED_FORMATS = [".jpg", ".jpeg", ".png", ".bmp"]

DEFAULT_PARAMS = {
    "preprocessing": {
        "blur_kernel": 5,
        "blur_sigma": 0
    },
    "sobel": {
        "ksize": 3,
        "dx": 1,
        "dy": 1,
        "scale": 1,
        "delta": 0
    },
    "laplacian": {
        "ksize": 3,
        "scale": 1,
        "delta": 0
    },
    "canny": {
        "threshold1": 50,
        "threshold2": 150,
        "apertureSize": 3,
        "L2gradient": False
    },
    "optimization": {
        "morph_kernel_size": 3,
        "dilate_iterations": 1,
        "erode_iterations": 1
    }
}
