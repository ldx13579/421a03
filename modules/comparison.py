import cv2
import numpy as np
import matplotlib
import os
import sys
from typing import Dict, List, Optional, Tuple, Any

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import logger, validate_image, check_gui_available, check_matplotlib_backend

matplotlib_backend = check_matplotlib_backend()
logger.info(f"Matplotlib后端设置为: {matplotlib_backend}")

import matplotlib.pyplot as plt

from .edge_detection import EdgeDetector
from .preprocessing import Preprocessor

class ComparisonViewer:
    def __init__(self):
        self.edge_detector = EdgeDetector()
        self.preprocessor = Preprocessor()
        logger.info("ComparisonViewer 初始化完成")
    
    def _safe_bgr_to_rgb(self, image: np.ndarray) -> np.ndarray:
        """
        安全地将BGR图像转换为RGB
        
        Args:
            image: 输入图像
        
        Returns:
            RGB图像
        """
        valid, error_msg = validate_image(image, allow_empty=False)
        if not valid:
            logger.error(f"_safe_bgr_to_rgb - 图像验证失败: {error_msg}")
            raise ValueError(error_msg)
        
        if len(image.shape) == 2:
            return image
        
        if image.shape[2] == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        elif image.shape[2] == 4:
            return cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA)
        else:
            return image
    
    def compare_all_methods(self, image: np.ndarray,
                           preprocess_params: Optional[Dict] = None,
                           algorithm_params: Optional[Dict] = None) -> Dict[str, np.ndarray]:
        """
        使用所有边缘检测算法处理图像
        
        Args:
            image: 输入图像
            preprocess_params: 预处理参数
            algorithm_params: 各算法的参数
        
        Returns:
            字典，包含各算法的边缘检测结果
        """
        valid, error_msg = validate_image(image, allow_empty=False)
        if not valid:
            logger.error(f"compare_all_methods - 图像验证失败: {error_msg}")
            raise ValueError(error_msg)
        
        try:
            if preprocess_params is None:
                preprocess_params = {}
            if algorithm_params is None:
                algorithm_params = {}
            
            logger.info("开始所有算法对比处理")
            
            gray, denoised = self.preprocessor.preprocess(image, **preprocess_params)
            
            methods = ["sobel", "laplacian", "canny", "prewitt", "roberts"]
            results = {}
            
            results["Original"] = image
            results["Gray"] = gray
            results["Denoised"] = denoised
            
            for method in methods:
                params = algorithm_params.get(method, {})
                try:
                    result = self.edge_detector.detect(denoised, method=method, **params)
                    results[method.capitalize()] = result
                    logger.debug(f"算法 {method} 处理完成")
                except Exception as e:
                    logger.error(f"算法 {method} 执行失败: {type(e).__name__}: {e}")
            
            logger.info(f"所有算法对比处理完成，共生成 {len(results)} 个结果")
            return results
            
        except Exception as e:
            logger.error(f"compare_all_methods时发生异常: {type(e).__name__}: {e}")
            raise
    
    def create_comparison_grid(self, results: Dict[str, np.ndarray],
                                figsize: Tuple[int, int] = (15, 10),
                                cols: int = 3) -> plt.Figure:
        """
        创建对比展示的网格图
        
        Args:
            results: 各算法结果的字典
            figsize: 图像大小
            cols: 每行显示的图像数量
        
        Returns:
            matplotlib Figure对象
        """
        try:
            if not results:
                logger.error("create_comparison_grid - 结果字典为空")
                raise ValueError("结果字典为空")
            
            n = len(results)
            rows = (n + cols - 1) // cols
            
            logger.debug(f"创建对比网格: {n} 个图像, {rows} 行 x {cols} 列")
            
            fig, axes = plt.subplots(rows, cols, figsize=figsize)
            axes = axes.flatten() if n > 1 else [axes]
            
            for idx, (title, img) in enumerate(results.items()):
                if idx < len(axes):
                    ax = axes[idx]
                    
                    valid, error_msg = validate_image(img, allow_empty=False)
                    if not valid:
                        logger.warning(f"图像验证失败，跳过: {error_msg}")
                        ax.text(0.5, 0.5, f"无效图像\n{error_msg}", 
                               ha='center', va='center', transform=ax.transAxes)
                        ax.axis("off")
                        continue
                    
                    if len(img.shape) == 3:
                        ax.imshow(self._safe_bgr_to_rgb(img))
                    else:
                        ax.imshow(img, cmap="gray")
                    ax.set_title(title, fontsize=12, fontweight="bold")
                    ax.axis("off")
            
            for idx in range(len(results), len(axes)):
                axes[idx].axis("off")
            
            plt.tight_layout()
            logger.info("对比网格创建完成")
            return fig
            
        except Exception as e:
            logger.error(f"create_comparison_grid时发生异常: {type(e).__name__}: {e}")
            raise
    
    def show_comparison(self, results: Dict[str, np.ndarray],
                       figsize: Tuple[int, int] = (15, 10),
                       cols: int = 3) -> bool:
        """
        显示对比图
        
        Args:
            results: 各算法结果的字典
            figsize: 图像大小
            cols: 每行显示的图像数量
        
        Returns:
            True 如果成功显示，False 否则
        """
        try:
            gui_available = check_gui_available()
            
            if not gui_available:
                logger.warning("无GUI环境，无法显示图像。请使用save_comparison保存到文件。")
                return False
            
            fig = self.create_comparison_grid(results, figsize, cols)
            plt.show()
            logger.info("对比图显示完成")
            return True
            
        except Exception as e:
            logger.error(f"show_comparison时发生异常: {type(e).__name__}: {e}")
            return False
    
    def save_comparison(self, results: Dict[str, np.ndarray],
                        output_path: str,
                        figsize: Tuple[int, int] = (15, 10),
                        cols: int = 3,
                        dpi: int = 150) -> bool:
        """
        保存对比图到文件
        
        Args:
            results: 各算法结果的字典
            output_path: 输出文件路径
            figsize: 图像大小
            cols: 每行显示的图像数量
            dpi: 分辨率
        
        Returns:
            True 如果成功保存，False 否则
        """
        try:
            if not output_path or not isinstance(output_path, str):
                logger.error(f"save_comparison - 输出路径无效: {output_path}")
                return False
            
            fig = self.create_comparison_grid(results, figsize, cols)
            
            output_dir = os.path.dirname(output_path)
            if output_dir and not os.path.exists(output_dir):
                os.makedirs(output_dir, exist_ok=True)
                logger.info(f"创建输出目录: {output_dir}")
            
            fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
            plt.close(fig)
            
            logger.info(f"对比图已保存到: {output_path}")
            return True
            
        except Exception as e:
            logger.error(f"save_comparison时发生异常: {type(e).__name__}: {e}")
            return False
    
    def create_param_grid_comparison(self, image: np.ndarray,
                                      method: str,
                                      param_name: str,
                                      param_values: List[Any],
                                      preprocess_params: Optional[Dict] = None) -> Dict[str, np.ndarray]:
        """
        创建同一算法不同参数的对比
        
        Args:
            image: 输入图像
            method: 边缘检测算法
            param_name: 参数名称
            param_values: 参数值列表
            preprocess_params: 预处理参数
        
        Returns:
            字典，包含不同参数的结果
        """
        valid, error_msg = validate_image(image, allow_empty=False)
        if not valid:
            logger.error(f"create_param_grid_comparison - 图像验证失败: {error_msg}")
            raise ValueError(error_msg)
        
        try:
            if preprocess_params is None:
                preprocess_params = {}
            
            if not param_values:
                logger.error("param_values列表为空")
                raise ValueError("param_values列表不能为空")
            
            logger.info(f"开始参数网格对比: method={method}, param={param_name}")
            
            gray, denoised = self.preprocessor.preprocess(image, **preprocess_params)
            
            results = {"Original (Gray)": gray}
            
            for value in param_values:
                params = {param_name: value}
                try:
                    result = self.edge_detector.detect(denoised, method=method, **params)
                    results[f"{method.capitalize()} ({param_name}={value})"] = result
                    logger.debug(f"参数 {value} 处理完成")
                except Exception as e:
                    logger.error(f"参数 {value} 执行失败: {type(e).__name__}: {e}")
            
            logger.info(f"参数网格对比处理完成，共生成 {len(results)} 个结果")
            return results
            
        except Exception as e:
            logger.error(f"create_param_grid_comparison时发生异常: {type(e).__name__}: {e}")
            raise
    
    def create_side_by_side_comparison(self, image1: np.ndarray,
                                        image2: np.ndarray,
                                        title1: str = "Image 1",
                                        title2: str = "Image 2",
                                        figsize: Tuple[int, int] = (12, 6)) -> plt.Figure:
        """
        创建两张图像的并排对比
        
        Args:
            image1: 第一张图像
            image2: 第二张图像
            title1: 第一张标题
            title2: 第二张标题
            figsize: 图像大小
        
        Returns:
            matplotlib Figure对象
        """
        try:
            valid1, error_msg1 = validate_image(image1, allow_empty=False)
            valid2, error_msg2 = validate_image(image2, allow_empty=False)
            
            if not valid1:
                logger.error(f"create_side_by_side_comparison - image1验证失败: {error_msg1}")
                raise ValueError(f"image1: {error_msg1}")
            if not valid2:
                logger.error(f"create_side_by_side_comparison - image2验证失败: {error_msg2}")
                raise ValueError(f"image2: {error_msg2}")
            
            logger.debug("创建并排对比图")
            
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
            
            if len(image1.shape) == 3:
                ax1.imshow(self._safe_bgr_to_rgb(image1))
            else:
                ax1.imshow(image1, cmap="gray")
            ax1.set_title(title1, fontsize=14, fontweight="bold")
            ax1.axis("off")
            
            if len(image2.shape) == 3:
                ax2.imshow(self._safe_bgr_to_rgb(image2))
            else:
                ax2.imshow(image2, cmap="gray")
            ax2.set_title(title2, fontsize=14, fontweight="bold")
            ax2.axis("off")
            
            plt.tight_layout()
            logger.info("并排对比图创建完成")
            return fig
            
        except Exception as e:
            logger.error(f"create_side_by_side_comparison时发生异常: {type(e).__name__}: {e}")
            raise
