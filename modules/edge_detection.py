import cv2
import numpy as np
from typing import Dict, Any, Optional, Tuple
import os

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import logger, validate_image, safe_get_image_shape

class EdgeDetector:
    def __init__(self):
        logger.info("EdgeDetector 初始化完成")
    
    def _validate_gray_image(self, image: np.ndarray, function_name: str) -> np.ndarray:
        """
        验证并确保图像为灰度格式
        
        Args:
            image: 输入图像
            function_name: 函数名，用于日志
        
        Returns:
            灰度图像
        """
        valid, error_msg = validate_image(image, allow_empty=False)
        if not valid:
            logger.error(f"{function_name} - 图像验证失败: {error_msg}")
            raise ValueError(error_msg)
        
        if len(image.shape) == 3:
            if image.shape[2] == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                logger.debug(f"{function_name} - 将BGR图像转换为灰度")
            elif image.shape[2] == 4:
                gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
                logger.debug(f"{function_name} - 将BGRA图像转换为灰度")
            else:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            return gray
        
        return image
    
    def sobel(self, image: np.ndarray,
              ksize: int = 3,
              dx: int = 1,
              dy: int = 1,
              scale: float = 1.0,
              delta: float = 0.0,
              borderType: int = cv2.BORDER_DEFAULT) -> np.ndarray:
        """
        Sobel边缘检测算法
        
        Args:
            image: 输入灰度图像
            ksize: 卷积核大小 (1, 3, 5, 7)
            dx: x方向导数阶数
            dy: y方向导数阶数
            scale: 缩放因子
            delta: 偏移值
            borderType: 边界处理方式
        
        Returns:
            边缘检测结果
        """
        try:
            gray = self._validate_gray_image(image, "Sobel")
            
            valid_ksizes = [1, 3, 5, 7]
            if ksize not in valid_ksizes:
                logger.warning(f"Sobel - 无效的ksize: {ksize}, 调整为最近的有效值")
                ksize = min(valid_ksizes, key=lambda x: abs(x - ksize))
            
            if dx < 0 or dy < 0:
                logger.error(f"Sobel - dx和dy必须为非负值: dx={dx}, dy={dy}")
                raise ValueError("dx和dy必须为非负值")
            
            if dx == 0 and dy == 0:
                logger.error("Sobel - dx和dy不能同时为0")
                raise ValueError("dx和dy不能同时为0")
            
            logger.debug(f"Sobel - 参数: ksize={ksize}, dx={dx}, dy={dy}, scale={scale}")
            
            grad_x = cv2.Sobel(gray, cv2.CV_64F, dx if dx > 0 else 0, 0, 
                              ksize=ksize, scale=scale, delta=delta, borderType=borderType)
            grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, dy if dy > 0 else 0, 
                              ksize=ksize, scale=scale, delta=delta, borderType=borderType)
            
            abs_grad_x = cv2.convertScaleAbs(grad_x)
            abs_grad_y = cv2.convertScaleAbs(grad_y)
            
            if dx == 0:
                result = abs_grad_y
            elif dy == 0:
                result = abs_grad_x
            else:
                result = cv2.addWeighted(abs_grad_x, 0.5, abs_grad_y, 0.5, 0)
            
            logger.info("Sobel边缘检测完成")
            return result
            
        except Exception as e:
            logger.error(f"Sobel边缘检测时发生异常: {type(e).__name__}: {e}")
            raise
    
    def laplacian(self, image: np.ndarray,
                  ksize: int = 3,
                  scale: float = 1.0,
                  delta: float = 0.0,
                  borderType: int = cv2.BORDER_DEFAULT) -> np.ndarray:
        """
        Laplacian边缘检测算法
        
        Args:
            image: 输入灰度图像
            ksize: 卷积核大小 (1, 3, 5, 7)
            scale: 缩放因子
            delta: 偏移值
            borderType: 边界处理方式
        
        Returns:
            边缘检测结果
        """
        try:
            gray = self._validate_gray_image(image, "Laplacian")
            
            valid_ksizes = [1, 3, 5, 7]
            if ksize not in valid_ksizes:
                logger.warning(f"Laplacian - 无效的ksize: {ksize}, 调整为最近的有效值")
                ksize = min(valid_ksizes, key=lambda x: abs(x - ksize))
            
            logger.debug(f"Laplacian - 参数: ksize={ksize}, scale={scale}")
            
            laplacian = cv2.Laplacian(gray, cv2.CV_64F, ksize=ksize,
                                       scale=scale, delta=delta, borderType=borderType)
            result = cv2.convertScaleAbs(laplacian)
            
            logger.info("Laplacian边缘检测完成")
            return result
            
        except Exception as e:
            logger.error(f"Laplacian边缘检测时发生异常: {type(e).__name__}: {e}")
            raise
    
    def canny(self, image: np.ndarray,
              threshold1: float = 50.0,
              threshold2: float = 150.0,
              apertureSize: int = 3,
              L2gradient: bool = False) -> np.ndarray:
        """
        Canny边缘检测算法
        
        Args:
            image: 输入灰度图像
            threshold1: 低阈值
            threshold2: 高阈值
            apertureSize: Sobel算子孔径大小 (3, 5, 7)
            L2gradient: 是否使用L2范数计算梯度
        
        Returns:
            边缘检测结果
        """
        try:
            gray = self._validate_gray_image(image, "Canny")
            
            threshold1 = max(0, min(threshold1, 255))
            threshold2 = max(0, min(threshold2, 255))
            
            if threshold1 > threshold2:
                logger.warning(f"Canny - 低阈值({threshold1})大于高阈值({threshold2})，将交换它们")
                threshold1, threshold2 = threshold2, threshold1
            
            valid_apertures = [3, 5, 7]
            if apertureSize not in valid_apertures:
                logger.warning(f"Canny - 无效的apertureSize: {apertureSize}, 调整为最近的有效值")
                apertureSize = min(valid_apertures, key=lambda x: abs(x - apertureSize))
            
            logger.debug(f"Canny - 参数: threshold1={threshold1}, threshold2={threshold2}, apertureSize={apertureSize}")
            
            result = cv2.Canny(gray, threshold1, threshold2, 
                              apertureSize=apertureSize, L2gradient=L2gradient)
            
            logger.info("Canny边缘检测完成")
            return result
            
        except Exception as e:
            logger.error(f"Canny边缘检测时发生异常: {type(e).__name__}: {e}")
            raise
    
    def prewitt(self, image: np.ndarray) -> np.ndarray:
        """
        Prewitt边缘检测算法（自定义实现）
        
        Args:
            image: 输入灰度图像
        
        Returns:
            边缘检测结果
        """
        try:
            gray = self._validate_gray_image(image, "Prewitt")
            
            logger.debug("Prewitt - 开始边缘检测")
            
            kernel_x = np.array([[-1, 0, 1],
                                  [-1, 0, 1],
                                  [-1, 0, 1]], dtype=np.float32)
            
            kernel_y = np.array([[-1, -1, -1],
                                  [0, 0, 0],
                                  [1, 1, 1]], dtype=np.float32)
            
            grad_x = cv2.filter2D(gray, cv2.CV_64F, kernel_x)
            grad_y = cv2.filter2D(gray, cv2.CV_64F, kernel_y)
            
            abs_grad_x = cv2.convertScaleAbs(grad_x)
            abs_grad_y = cv2.convertScaleAbs(grad_y)
            
            result = cv2.addWeighted(abs_grad_x, 0.5, abs_grad_y, 0.5, 0)
            
            logger.info("Prewitt边缘检测完成")
            return result
            
        except Exception as e:
            logger.error(f"Prewitt边缘检测时发生异常: {type(e).__name__}: {e}")
            raise
    
    def roberts(self, image: np.ndarray) -> np.ndarray:
        """
        Roberts边缘检测算法（自定义实现）
        
        Args:
            image: 输入灰度图像
        
        Returns:
            边缘检测结果
        """
        try:
            gray = self._validate_gray_image(image, "Roberts")
            
            logger.debug("Roberts - 开始边缘检测")
            
            kernel_x = np.array([[1, 0],
                                  [0, -1]], dtype=np.float32)
            
            kernel_y = np.array([[0, 1],
                                  [-1, 0]], dtype=np.float32)
            
            grad_x = cv2.filter2D(gray, cv2.CV_64F, kernel_x)
            grad_y = cv2.filter2D(gray, cv2.CV_64F, kernel_y)
            
            abs_grad_x = cv2.convertScaleAbs(grad_x)
            abs_grad_y = cv2.convertScaleAbs(grad_y)
            
            result = cv2.addWeighted(abs_grad_x, 0.5, abs_grad_y, 0.5, 0)
            
            logger.info("Roberts边缘检测完成")
            return result
            
        except Exception as e:
            logger.error(f"Roberts边缘检测时发生异常: {type(e).__name__}: {e}")
            raise
    
    def detect(self, image: np.ndarray,
               method: str = "canny",
               **kwargs) -> np.ndarray:
        """
        统一的边缘检测接口
        
        Args:
            image: 输入图像（灰度或彩色）
            method: 检测方法 ("sobel", "laplacian", "canny", "prewitt", "roberts")
            **kwargs: 各算法的参数
        
        Returns:
            边缘检测结果
        """
        valid, error_msg = validate_image(image, allow_empty=False)
        if not valid:
            logger.error(f"detect - 图像验证失败: {error_msg}")
            raise ValueError(error_msg)
        
        try:
            method = method.lower()
            logger.info(f"开始边缘检测: method={method}")
            
            if method == "sobel":
                return self.sobel(image, **kwargs)
            elif method == "laplacian":
                return self.laplacian(image, **kwargs)
            elif method == "canny":
                return self.canny(image, **kwargs)
            elif method == "prewitt":
                return self.prewitt(image)
            elif method == "roberts":
                return self.roberts(image)
            else:
                error_msg = f"不支持的边缘检测方法: {method}, 支持: sobel, laplacian, canny, prewitt, roberts"
                logger.error(error_msg)
                raise ValueError(error_msg)
                
        except Exception as e:
            logger.error(f"边缘检测失败: {type(e).__name__}: {e}")
            raise
