import cv2
import numpy as np
from typing import Dict, Any, Optional, Tuple

class EdgeDetector:
    def __init__(self):
        pass
    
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
        grad_x = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=ksize, 
                           scale=scale, delta=delta, borderType=borderType)
        grad_y = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=ksize, 
                           scale=scale, delta=delta, borderType=borderType)
        
        abs_grad_x = cv2.convertScaleAbs(grad_x)
        abs_grad_y = cv2.convertScaleAbs(grad_y)
        
        result = cv2.addWeighted(abs_grad_x, 0.5, abs_grad_y, 0.5, 0)
        return result
    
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
        laplacian = cv2.Laplacian(image, cv2.CV_64F, ksize=ksize,
                                   scale=scale, delta=delta, borderType=borderType)
        result = cv2.convertScaleAbs(laplacian)
        return result
    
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
            apertureSize: Sobel算子孔径大小
            L2gradient: 是否使用L2范数计算梯度
        
        Returns:
            边缘检测结果
        """
        result = cv2.Canny(image, threshold1, threshold2, 
                           apertureSize=apertureSize, L2gradient=L2gradient)
        return result
    
    def prewitt(self, image: np.ndarray) -> np.ndarray:
        """
        Prewitt边缘检测算法（自定义实现）
        
        Args:
            image: 输入灰度图像
        
        Returns:
            边缘检测结果
        """
        kernel_x = np.array([[-1, 0, 1],
                              [-1, 0, 1],
                              [-1, 0, 1]], dtype=np.float32)
        
        kernel_y = np.array([[-1, -1, -1],
                              [0, 0, 0],
                              [1, 1, 1]], dtype=np.float32)
        
        grad_x = cv2.filter2D(image, cv2.CV_64F, kernel_x)
        grad_y = cv2.filter2D(image, cv2.CV_64F, kernel_y)
        
        abs_grad_x = cv2.convertScaleAbs(grad_x)
        abs_grad_y = cv2.convertScaleAbs(grad_y)
        
        result = cv2.addWeighted(abs_grad_x, 0.5, abs_grad_y, 0.5, 0)
        return result
    
    def roberts(self, image: np.ndarray) -> np.ndarray:
        """
        Roberts边缘检测算法（自定义实现）
        
        Args:
            image: 输入灰度图像
        
        Returns:
            边缘检测结果
        """
        kernel_x = np.array([[1, 0],
                              [0, -1]], dtype=np.float32)
        
        kernel_y = np.array([[0, 1],
                              [-1, 0]], dtype=np.float32)
        
        grad_x = cv2.filter2D(image, cv2.CV_64F, kernel_x)
        grad_y = cv2.filter2D(image, cv2.CV_64F, kernel_y)
        
        abs_grad_x = cv2.convertScaleAbs(grad_x)
        abs_grad_y = cv2.convertScaleAbs(grad_y)
        
        result = cv2.addWeighted(abs_grad_x, 0.5, abs_grad_y, 0.5, 0)
        return result
    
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
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        method = method.lower()
        
        if method == "sobel":
            return self.sobel(gray, **kwargs)
        elif method == "laplacian":
            return self.laplacian(gray, **kwargs)
        elif method == "canny":
            return self.canny(gray, **kwargs)
        elif method == "prewitt":
            return self.prewitt(gray)
        elif method == "roberts":
            return self.roberts(gray)
        else:
            raise ValueError(f"不支持的边缘检测方法: {method}")
