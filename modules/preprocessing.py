import cv2
import numpy as np
from typing import Optional, Tuple, Any
import os

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import logger, validate_image, validate_file_path, safe_get_image_shape

class Preprocessor:
    def __init__(self, blur_kernel: int = 5, blur_sigma: float = 0):
        self.blur_kernel = blur_kernel
        self.blur_sigma = blur_sigma
        logger.info("Preprocessor 初始化完成")
    
    def read_image(self, image_path: str) -> Optional[np.ndarray]:
        """
        读取图像文件，支持JPG、PNG、BMP格式
        
        Args:
            image_path: 图像文件路径
        
        Returns:
            图像数组 (BGR格式) 或 None
        """
        logger.info(f"尝试读取图像: {image_path}")
        
        valid, error_msg = validate_file_path(image_path, check_exists=True)
        if not valid:
            logger.error(f"文件路径验证失败: {error_msg}")
            raise ValueError(error_msg)
        
        try:
            image = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
            
            if image is None:
                error_msg = f"OpenCV无法读取图像文件: {image_path}"
                logger.error(error_msg)
                raise ValueError(error_msg)
            
            valid, error_msg = validate_image(image, allow_empty=False)
            if not valid:
                logger.error(f"图像验证失败: {error_msg}")
                raise ValueError(error_msg)
            
            if len(image.shape) == 3:
                if image.shape[2] == 4:
                    image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
                    logger.info("将4通道图像转换为3通道BGR格式")
                elif image.shape[2] == 3:
                    pass
                elif image.shape[2] == 1:
                    image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
                    logger.info("将单通道图像转换为3通道BGR格式")
            
            shape = safe_get_image_shape(image)
            logger.info(f"图像读取成功: {image_path}, 尺寸={shape}")
            
            return image
            
        except Exception as e:
            logger.error(f"读取图像时发生异常: {type(e).__name__}: {e}")
            raise
    
    def to_grayscale(self, image: np.ndarray) -> np.ndarray:
        """
        将彩色图像转换为灰度图像
        
        Args:
            image: 输入图像 (BGR或灰度)
        
        Returns:
            灰度图像
        """
        valid, error_msg = validate_image(image, allow_empty=False)
        if not valid:
            logger.error(f"灰度化 - 图像验证失败: {error_msg}")
            raise ValueError(error_msg)
        
        try:
            if len(image.shape) == 3:
                if image.shape[2] == 3:
                    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                    logger.debug("将BGR图像转换为灰度")
                elif image.shape[2] == 4:
                    gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
                    logger.debug("将BGRA图像转换为灰度")
                else:
                    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                gray = image
                logger.debug("图像已是灰度格式")
            
            return gray
            
        except Exception as e:
            logger.error(f"灰度化时发生异常: {type(e).__name__}: {e}")
            raise
    
    def gaussian_blur(self, image: np.ndarray, 
                      kernel_size: Optional[int] = None,
                      sigma: Optional[float] = None) -> np.ndarray:
        """
        使用高斯滤波去噪
        
        Args:
            image: 输入图像
            kernel_size: 卷积核大小 (必须为正奇数)
            sigma: 标准差
        
        Returns:
            去噪后的图像
        """
        valid, error_msg = validate_image(image, allow_empty=False)
        if not valid:
            logger.error(f"高斯滤波 - 图像验证失败: {error_msg}")
            raise ValueError(error_msg)
        
        try:
            ksize = kernel_size if kernel_size is not None else self.blur_kernel
            sigma_val = sigma if sigma is not None else self.blur_sigma
            
            ksize = max(1, ksize)
            if ksize % 2 == 0:
                ksize += 1
                logger.warning(f"卷积核大小调整为奇数: {ksize}")
            
            logger.debug(f"应用高斯滤波: kernel_size={ksize}, sigma={sigma_val}")
            result = cv2.GaussianBlur(image, (ksize, ksize), sigma_val)
            
            return result
            
        except Exception as e:
            logger.error(f"高斯滤波时发生异常: {type(e).__name__}: {e}")
            raise
    
    def median_blur(self, image: np.ndarray, kernel_size: int = 5) -> np.ndarray:
        """
        使用中值滤波去噪，对椒盐噪声效果更好
        
        Args:
            image: 输入图像
            kernel_size: 卷积核大小 (必须为正奇数)
        
        Returns:
            去噪后的图像
        """
        valid, error_msg = validate_image(image, allow_empty=False)
        if not valid:
            logger.error(f"中值滤波 - 图像验证失败: {error_msg}")
            raise ValueError(error_msg)
        
        try:
            kernel_size = max(1, kernel_size)
            if kernel_size % 2 == 0:
                kernel_size += 1
                logger.warning(f"卷积核大小调整为奇数: {kernel_size}")
            
            logger.debug(f"应用中值滤波: kernel_size={kernel_size}")
            result = cv2.medianBlur(image, kernel_size)
            
            return result
            
        except Exception as e:
            logger.error(f"中值滤波时发生异常: {type(e).__name__}: {e}")
            raise
    
    def bilateral_filter(self, image: np.ndarray, 
                         d: int = 9,
                         sigma_color: float = 75,
                         sigma_space: float = 75) -> np.ndarray:
        """
        双边滤波，在去噪的同时保持边缘
        
        Args:
            image: 输入图像
            d: 滤波直径
            sigma_color: 颜色空间标准差
            sigma_space: 坐标空间标准差
        
        Returns:
            去噪后的图像
        """
        valid, error_msg = validate_image(image, allow_empty=False)
        if not valid:
            logger.error(f"双边滤波 - 图像验证失败: {error_msg}")
            raise ValueError(error_msg)
        
        try:
            logger.debug(f"应用双边滤波: d={d}, sigma_color={sigma_color}, sigma_space={sigma_space}")
            result = cv2.bilateralFilter(image, d, sigma_color, sigma_space)
            
            return result
            
        except Exception as e:
            logger.error(f"双边滤波时发生异常: {type(e).__name__}: {e}")
            raise
    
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
        valid, error_msg = validate_image(image, allow_empty=False)
        if not valid:
            logger.error(f"预处理 - 图像验证失败: {error_msg}")
            raise ValueError(error_msg)
        
        try:
            logger.info(f"开始预处理: blur_method={blur_method}")
            
            gray = self.to_grayscale(image)
            
            blur_method = blur_method.lower()
            
            if blur_method == "gaussian":
                denoised = self.gaussian_blur(gray, **kwargs)
            elif blur_method == "median":
                denoised = self.median_blur(gray, **kwargs)
            elif blur_method == "bilateral":
                denoised = self.bilateral_filter(gray, **kwargs)
            else:
                logger.warning(f"未知的去噪方法: {blur_method}, 使用原始灰度图像")
                denoised = gray
            
            logger.info("预处理完成")
            return gray, denoised
            
        except Exception as e:
            logger.error(f"预处理时发生异常: {type(e).__name__}: {e}")
            raise
