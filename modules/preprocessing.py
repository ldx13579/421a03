import cv2
import numpy as np
from typing import Optional, Tuple

class Preprocessor:
    def __init__(self, blur_kernel: int = 5, blur_sigma: float = 0):
        self.blur_kernel = blur_kernel
        self.blur_sigma = blur_sigma
    
    def read_image(self, image_path: str) -> Optional[np.ndarray]:
        """读取图像文件，支持JPG、PNG、BMP格式"""
        try:
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"无法读取图像: {image_path}")
            return image
        except Exception as e:
            print(f"读取图像错误: {e}")
            return None
    
    def to_grayscale(self, image: np.ndarray) -> np.ndarray:
        """将彩色图像转换为灰度图像"""
        if len(image.shape) == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return image
    
    def gaussian_blur(self, image: np.ndarray, 
                      kernel_size: Optional[int] = None,
                      sigma: Optional[float] = None) -> np.ndarray:
        """使用高斯滤波去噪"""
        ksize = kernel_size if kernel_size is not None else self.blur_kernel
        sigma_val = sigma if sigma is not None else self.blur_sigma
        
        ksize = max(1, ksize)
        if ksize % 2 == 0:
            ksize += 1
        
        return cv2.GaussianBlur(image, (ksize, ksize), sigma_val)
    
    def median_blur(self, image: np.ndarray, kernel_size: int = 5) -> np.ndarray:
        """使用中值滤波去噪，对椒盐噪声效果更好"""
        kernel_size = max(1, kernel_size)
        if kernel_size % 2 == 0:
            kernel_size += 1
        
        return cv2.medianBlur(image, kernel_size)
    
    def bilateral_filter(self, image: np.ndarray, 
                         d: int = 9,
                         sigma_color: float = 75,
                         sigma_space: float = 75) -> np.ndarray:
        """双边滤波，在去噪的同时保持边缘"""
        return cv2.bilateralFilter(image, d, sigma_color, sigma_space)
    
    def preprocess(self, image: np.ndarray, 
                   blur_method: str = "gaussian",
                   **kwargs) -> Tuple[np.ndarray, np.ndarray]:
        """
        完整的预处理流程：灰度化 -> 去噪
        
        Args:
            image: 输入图像
            blur_method: 去噪方法 ("gaussian", "median", "bilateral")
            **kwargs: 各滤波方法的参数
        
        Returns:
            (灰度图像, 去噪后的图像)
        """
        gray = self.to_grayscale(image)
        
        if blur_method == "gaussian":
            denoised = self.gaussian_blur(gray, **kwargs)
        elif blur_method == "median":
            denoised = self.median_blur(gray, **kwargs)
        elif blur_method == "bilateral":
            denoised = self.bilateral_filter(gray, **kwargs)
        else:
            denoised = gray
        
        return gray, denoised
