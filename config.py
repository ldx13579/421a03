import os
import logging
import sys
import io
from typing import Optional, Tuple, Any
import numpy as np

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

class UTF8StreamHandler(logging.StreamHandler):
    def __init__(self, stream=None):
        super().__init__(stream)
        self.encoding = 'utf-8'
    
    def emit(self, record):
        try:
            msg = self.format(record)
            stream = self.stream
            if hasattr(stream, 'buffer'):
                stream.buffer.write((msg + self.terminator).encode(self.encoding, errors='replace'))
            else:
                stream.write(msg + self.terminator)
            self.flush()
        except Exception:
            self.handleError(record)

logger = logging.getLogger("EdgeDetection")
logger.setLevel(logging.INFO)

if not logger.handlers:
    handler = UTF8StreamHandler(sys.stdout)
    handler.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    handler.setFormatter(formatter)
    logger.addHandler(handler)


def check_gui_available() -> bool:
    """
    检查GUI环境是否可用
    
    Returns:
        True 如果GUI环境可用，否则False
    """
    try:
        import tkinter as tk
        root = tk.Tk()
        root.destroy()
        return True
    except Exception as e:
        logger.warning(f"GUI环境不可用: {e}")
        return False


def check_matplotlib_backend() -> str:
    """
    检查并返回适合当前环境的matplotlib后端
    
    Returns:
        后端名称
    """
    import matplotlib
    gui_available = check_gui_available()
    
    if gui_available:
        try:
            matplotlib.use('TkAgg', force=False)
            return 'TkAgg'
        except Exception:
            pass
    
    matplotlib.use('Agg', force=False)
    return 'Agg'


def validate_image(image: Any, allow_empty: bool = False) -> Tuple[bool, str]:
    """
    验证输入图像是否有效
    
    Args:
        image: 待验证的图像
        allow_empty: 是否允许空图像
    
    Returns:
        (是否有效, 错误信息)
    """
    if image is None:
        if allow_empty:
            return True, ""
        return False, "图像为空 (None)"
    
    if not isinstance(image, np.ndarray):
        return False, f"图像类型无效: {type(image)}, 期望 numpy.ndarray"
    
    if image.size == 0:
        return False, "图像数据为空 (size=0)"
    
    if len(image.shape) not in [2, 3]:
        return False, f"图像维度无效: {len(image.shape)}, 期望 2 或 3"
    
    if len(image.shape) == 3:
        if image.shape[2] not in [1, 3, 4]:
            return False, f"图像通道数无效: {image.shape[2]}, 期望 1, 3 或 4"
    
    if image.dtype not in [np.uint8, np.float32, np.float64]:
        return False, f"图像数据类型无效: {image.dtype}"
    
    return True, ""


def validate_file_path(file_path: str, check_exists: bool = True) -> Tuple[bool, str]:
    """
    验证文件路径是否有效
    
    Args:
        file_path: 文件路径
        check_exists: 是否检查文件存在
    
    Returns:
        (是否有效, 错误信息)
    """
    if not file_path or not isinstance(file_path, str):
        return False, f"文件路径无效: {file_path}"
    
    if check_exists:
        if not os.path.exists(file_path):
            return False, f"文件不存在: {file_path}"
        
        if not os.path.isfile(file_path):
            return False, f"路径不是文件: {file_path}"
    
    ext = os.path.splitext(file_path)[1].lower()
    if ext and ext not in SUPPORTED_FORMATS:
        return False, f"不支持的文件格式: {ext}, 支持: {SUPPORTED_FORMATS}"
    
    return True, ""


def safe_get_image_shape(image: Any) -> Optional[Tuple[int, int, int]]:
    """
    安全获取图像形状
    
    Args:
        image: 输入图像
    
    Returns:
        (高度, 宽度, 通道数) 或 None
    """
    valid, _ = validate_image(image, allow_empty=False)
    if not valid:
        return None
    
    if len(image.shape) == 2:
        return (image.shape[0], image.shape[1], 1)
    
    return (image.shape[0], image.shape[1], image.shape[2])
