import cv2
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Optional, Tuple, Any
from .edge_detection import EdgeDetector
from .preprocessing import Preprocessor

class ComparisonViewer:
    def __init__(self):
        self.edge_detector = EdgeDetector()
        self.preprocessor = Preprocessor()
    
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
        if preprocess_params is None:
            preprocess_params = {}
        if algorithm_params is None:
            algorithm_params = {}
        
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
            except Exception as e:
                print(f"算法 {method} 执行失败: {e}")
        
        return results
    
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
        n = len(results)
        rows = (n + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=figsize)
        axes = axes.flatten() if n > 1 else [axes]
        
        for idx, (title, img) in enumerate(results.items()):
            if idx < len(axes):
                ax = axes[idx]
                if len(img.shape) == 3:
                    ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                else:
                    ax.imshow(img, cmap="gray")
                ax.set_title(title, fontsize=12, fontweight="bold")
                ax.axis("off")
        
        for idx in range(len(results), len(axes)):
            axes[idx].axis("off")
        
        plt.tight_layout()
        return fig
    
    def show_comparison(self, results: Dict[str, np.ndarray],
                       figsize: Tuple[int, int] = (15, 10),
                       cols: int = 3) -> None:
        """
        显示对比图
        
        Args:
            results: 各算法结果的字典
            figsize: 图像大小
            cols: 每行显示的图像数量
        """
        fig = self.create_comparison_grid(results, figsize, cols)
        plt.show()
    
    def save_comparison(self, results: Dict[str, np.ndarray],
                        output_path: str,
                        figsize: Tuple[int, int] = (15, 10),
                        cols: int = 3,
                        dpi: int = 150) -> None:
        """
        保存对比图到文件
        
        Args:
            results: 各算法结果的字典
            output_path: 输出文件路径
            figsize: 图像大小
            cols: 每行显示的图像数量
            dpi: 分辨率
        """
        fig = self.create_comparison_grid(results, figsize, cols)
        fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
    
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
        if preprocess_params is None:
            preprocess_params = {}
        
        gray, denoised = self.preprocessor.preprocess(image, **preprocess_params)
        
        results = {"Original (Gray)": gray}
        
        for value in param_values:
            params = {param_name: value}
            try:
                result = self.edge_detector.detect(denoised, method=method, **params)
                results[f"{method.capitalize()} ({param_name}={value})"] = result
            except Exception as e:
                print(f"参数 {value} 执行失败: {e}")
        
        return results
    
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
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        
        if len(image1.shape) == 3:
            ax1.imshow(cv2.cvtColor(image1, cv2.COLOR_BGR2RGB))
        else:
            ax1.imshow(image1, cmap="gray")
        ax1.set_title(title1, fontsize=14, fontweight="bold")
        ax1.axis("off")
        
        if len(image2.shape) == 3:
            ax2.imshow(cv2.cvtColor(image2, cv2.COLOR_BGR2RGB))
        else:
            ax2.imshow(image2, cmap="gray")
        ax2.set_title(title2, fontsize=14, fontweight="bold")
        ax2.axis("off")
        
        plt.tight_layout()
        return fig
