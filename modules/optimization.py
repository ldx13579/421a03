import cv2
import numpy as np
from typing import Optional, Tuple, Any
import os

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import logger, validate_image, safe_get_image_shape

class EdgeOptimizer:
    def __init__(self, morph_kernel_size: int = 3):
        self.morph_kernel_size = morph_kernel_size
        logger.info("EdgeOptimizer 初始化完成")
    
    def _get_kernel(self, size: Optional[int] = None, 
                    shape: int = cv2.MORPH_RECT) -> np.ndarray:
        """获取形态学操作的结构元素"""
        try:
            ksize = size if size is not None else self.morph_kernel_size
            ksize = max(1, ksize)
            if ksize % 2 == 0:
                ksize += 1
                logger.warning(f"形态学核大小调整为奇数: {ksize}")
            
            return cv2.getStructuringElement(shape, (ksize, ksize))
        except Exception as e:
            logger.error(f"获取形态学核时发生异常: {type(e).__name__}: {e}")
            raise
    
    def remove_small_noise(self, edge_image: np.ndarray,
                           min_area: int = 10) -> np.ndarray:
        """
        移除小的噪声点
        
        Args:
            edge_image: 输入的边缘二值图像
            min_area: 最小连通区域面积
        
        Returns:
            去噪后的边缘图像
        """
        valid, error_msg = validate_image(edge_image, allow_empty=False)
        if not valid:
            logger.error(f"remove_small_noise - 图像验证失败: {error_msg}")
            raise ValueError(error_msg)
        
        try:
            min_area = max(1, min_area)
            logger.debug(f"remove_small_noise - 参数: min_area={min_area}")
            
            if len(edge_image.shape) == 3:
                if edge_image.shape[2] == 3:
                    gray = cv2.cvtColor(edge_image, cv2.COLOR_BGR2GRAY)
                elif edge_image.shape[2] == 4:
                    gray = cv2.cvtColor(edge_image, cv2.COLOR_BGRA2GRAY)
                else:
                    gray = cv2.cvtColor(edge_image, cv2.COLOR_BGR2GRAY)
            else:
                gray = edge_image
            
            _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            
            num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
                binary, connectivity=8
            )
            
            result = np.zeros_like(binary)
            
            for i in range(1, num_labels):
                area = stats[i, cv2.CC_STAT_AREA]
                if area >= min_area:
                    result[labels == i] = 255
            
            logger.info(f"remove_small_noise - 完成，保留了 {num_labels - 1} 个连通区域中的较大者")
            return result
            
        except Exception as e:
            logger.error(f"remove_small_noise时发生异常: {type(e).__name__}: {e}")
            raise
    
    def connect_breakpoints(self, edge_image: np.ndarray,
                            kernel_size: Optional[int] = None,
                            iterations: int = 1) -> np.ndarray:
        """
        连接边缘断点，使用形态学膨胀操作
        
        Args:
            edge_image: 输入的边缘图像
            kernel_size: 结构元素大小
            iterations: 膨胀迭代次数
        
        Returns:
            连接后的边缘图像
        """
        valid, error_msg = validate_image(edge_image, allow_empty=False)
        if not valid:
            logger.error(f"connect_breakpoints - 图像验证失败: {error_msg}")
            raise ValueError(error_msg)
        
        try:
            iterations = max(1, iterations)
            logger.debug(f"connect_breakpoints - 参数: kernel_size={kernel_size}, iterations={iterations}")
            
            kernel = self._get_kernel(kernel_size)
            dilated = cv2.dilate(edge_image, kernel, iterations=iterations)
            
            logger.info("connect_breakpoints - 完成")
            return dilated
            
        except Exception as e:
            logger.error(f"connect_breakpoints时发生异常: {type(e).__name__}: {e}")
            raise
    
    def thin_edges(self, edge_image: np.ndarray) -> np.ndarray:
        """
        边缘细化（骨架化），使边缘线条变细
        
        Args:
            edge_image: 输入的边缘图像
        
        Returns:
            细化后的边缘图像
        """
        valid, error_msg = validate_image(edge_image, allow_empty=False)
        if not valid:
            logger.error(f"thin_edges - 图像验证失败: {error_msg}")
            raise ValueError(error_msg)
        
        try:
            logger.debug("thin_edges - 开始边缘细化")
            
            if len(edge_image.shape) == 3:
                if edge_image.shape[2] == 3:
                    gray = cv2.cvtColor(edge_image, cv2.COLOR_BGR2GRAY)
                elif edge_image.shape[2] == 4:
                    gray = cv2.cvtColor(edge_image, cv2.COLOR_BGRA2GRAY)
                else:
                    gray = cv2.cvtColor(edge_image, cv2.COLOR_BGR2GRAY)
            else:
                gray = edge_image
            
            _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            
            size = np.size(binary)
            skel = np.zeros(binary.shape, np.uint8)
            
            element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
            done = False
            iteration_count = 0
            
            while not done:
                eroded = cv2.erode(binary, element)
                temp = cv2.dilate(eroded, element)
                temp = cv2.subtract(binary, temp)
                skel = cv2.bitwise_or(skel, temp)
                binary = eroded.copy()
                
                zeros = size - cv2.countNonZero(binary)
                if zeros == size:
                    done = True
                
                iteration_count += 1
                if iteration_count > 1000:
                    logger.warning("thin_edges - 达到最大迭代次数，提前退出")
                    done = True
            
            logger.info(f"thin_edges - 完成，迭代次数: {iteration_count}")
            return skel
            
        except Exception as e:
            logger.error(f"thin_edges时发生异常: {type(e).__name__}: {e}")
            raise
    
    def morphological_close(self, edge_image: np.ndarray,
                           kernel_size: Optional[int] = None,
                           iterations: int = 1) -> np.ndarray:
        """
        形态学闭运算：先膨胀后腐蚀，用于填充小孔洞
        
        Args:
            edge_image: 输入的边缘图像
            kernel_size: 结构元素大小
            iterations: 迭代次数
        
        Returns:
            闭运算后的图像
        """
        valid, error_msg = validate_image(edge_image, allow_empty=False)
        if not valid:
            logger.error(f"morphological_close - 图像验证失败: {error_msg}")
            raise ValueError(error_msg)
        
        try:
            iterations = max(1, iterations)
            logger.debug(f"morphological_close - 参数: kernel_size={kernel_size}, iterations={iterations}")
            
            kernel = self._get_kernel(kernel_size)
            closed = cv2.morphologyEx(edge_image, cv2.MORPH_CLOSE, kernel, iterations=iterations)
            
            logger.info("morphological_close - 完成")
            return closed
            
        except Exception as e:
            logger.error(f"morphological_close时发生异常: {type(e).__name__}: {e}")
            raise
    
    def morphological_open(self, edge_image: np.ndarray,
                          kernel_size: Optional[int] = None,
                          iterations: int = 1) -> np.ndarray:
        """
        形态学开运算：先腐蚀后膨胀，用于去除小的亮点
        
        Args:
            edge_image: 输入的边缘图像
            kernel_size: 结构元素大小
            iterations: 迭代次数
        
        Returns:
            开运算后的图像
        """
        valid, error_msg = validate_image(edge_image, allow_empty=False)
        if not valid:
            logger.error(f"morphological_open - 图像验证失败: {error_msg}")
            raise ValueError(error_msg)
        
        try:
            iterations = max(1, iterations)
            logger.debug(f"morphological_open - 参数: kernel_size={kernel_size}, iterations={iterations}")
            
            kernel = self._get_kernel(kernel_size)
            opened = cv2.morphologyEx(edge_image, cv2.MORPH_OPEN, kernel, iterations=iterations)
            
            logger.info("morphological_open - 完成")
            return opened
            
        except Exception as e:
            logger.error(f"morphological_open时发生异常: {type(e).__name__}: {e}")
            raise
    
    def optimize(self, edge_image: np.ndarray,
                 remove_noise: bool = True,
                 connect_breaks: bool = True,
                 thin_edges: bool = False,
                 min_noise_area: int = 10,
                 connect_kernel: int = 3,
                 connect_iterations: int = 1) -> np.ndarray:
        """
        综合优化流程
        
        Args:
            edge_image: 输入的边缘图像
            remove_noise: 是否去除小噪声
            connect_breaks: 是否连接断点
            thin_edges: 是否细化边缘
            min_noise_area: 最小噪声区域面积
            connect_kernel: 连接断点的核大小
            connect_iterations: 连接断点的迭代次数
        
        Returns:
            优化后的边缘图像
        """
        valid, error_msg = validate_image(edge_image, allow_empty=False)
        if not valid:
            logger.error(f"optimize - 图像验证失败: {error_msg}")
            raise ValueError(error_msg)
        
        try:
            logger.info(f"开始边缘优化: remove_noise={remove_noise}, connect_breaks={connect_breaks}, thin_edges={thin_edges}")
            
            result = edge_image.copy()
            
            if remove_noise:
                result = self.remove_small_noise(result, min_area=min_noise_area)
            
            if connect_breaks:
                result = self.connect_breakpoints(result, kernel_size=connect_kernel, 
                                                  iterations=connect_iterations)
                result = self.morphological_close(result, kernel_size=connect_kernel,
                                                  iterations=connect_iterations)
            
            if thin_edges:
                result = self.thin_edges(result)
            
            logger.info("边缘优化完成")
            return result
            
        except Exception as e:
            logger.error(f"optimize时发生异常: {type(e).__name__}: {e}")
            raise
