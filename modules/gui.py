import cv2
import numpy as np
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk
from typing import Optional, Dict, Any, Callable, Tuple
import os
import sys
import traceback
import threading
import queue
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    logger, validate_image, validate_file_path, 
    check_gui_available, safe_get_image_shape,
    DEFAULT_PARAMS, SUPPORTED_FORMATS
)

from .preprocessing import Preprocessor
from .edge_detection import EdgeDetector
from .optimization import EdgeOptimizer
from .comparison import ComparisonViewer


class SmartTaskManager:
    """
    智能任务管理器 - 解决以下问题：
    1. 防抖延迟，只在用户停止操作后提交任务
    2. 任务ID追踪，只处理最新任务的结果
    3. 旧任务结果被忽略，不会更新UI
    """
    
    DEBOUNCE_DELAY_MS = 300
    
    def __init__(self, root: tk.Tk, worker_func: Callable, result_callback: Callable):
        """
        Args:
            root: Tkinter根窗口
            worker_func: 后台执行的函数 (func(*args, **kwargs) -> result)
            result_callback: 结果回调函数 (callback(task_id, result) -> None)
        """
        self._root = root
        self._worker_func = worker_func
        self._result_callback = result_callback
        
        self._lock = threading.Lock()
        self._debounce_job_id = None
        self._latest_task_id = 0
        self._completed_task_id = 0
        
        self._worker_thread: Optional[threading.Thread] = None
        self._worker_running = False
        self._has_pending_task = False
        self._pending_args = ()
        self._pending_kwargs = {}
        
        self._result_queue = queue.Queue()
        self._check_result_job_id: Optional[str] = None
        
        self._start_result_checker()
    
    def _start_result_checker(self):
        """启动结果检查定时器"""
        def check_results():
            while True:
                try:
                    task_id, result = self._result_queue.get_nowait()
                    with self._lock:
                        if task_id == self._latest_task_id:
                            self._completed_task_id = task_id
                            self._root.after(0, lambda: self._result_callback(task_id, result))
                        else:
                            logger.debug(f"任务 {task_id} 已过时，忽略结果 (最新任务: {self._latest_task_id})")
                except queue.Empty:
                    break
            
            self._check_result_job_id = self._root.after(50, check_results)
        
        check_results()
    
    def submit(self, *args, **kwargs):
        """
        提交任务（带防抖）
        连续快速调用会被合并，只执行最后一次
        """
        with self._lock:
            if self._debounce_job_id is not None:
                try:
                    self._root.after_cancel(self._debounce_job_id)
                except Exception:
                    pass
                self._debounce_job_id = None
            
            self._pending_args = args
            self._pending_kwargs = kwargs
            self._has_pending_task = True
            
            def delayed_submit():
                with self._lock:
                    self._debounce_job_id = None
                    if self._has_pending_task:
                        self._latest_task_id += 1
                        task_id = self._latest_task_id
                        args_to_use = self._pending_args
                        kwargs_to_use = self._pending_kwargs
                        self._has_pending_task = False
                
                logger.debug(f"提交任务: task_id={task_id}")
                self._execute_task(task_id, args_to_use, kwargs_to_use)
            
            self._debounce_job_id = self._root.after(self.DEBOUNCE_DELAY_MS, delayed_submit)
    
    def submit_immediate(self, *args, **kwargs):
        """
        立即提交任务（不带防抖）
        用于打开图像等需要立即执行的操作
        """
        with self._lock:
            self._latest_task_id += 1
            task_id = self._latest_task_id
            
            if self._debounce_job_id is not None:
                try:
                    self._root.after_cancel(self._debounce_job_id)
                except Exception:
                    pass
                self._debounce_job_id = None
            self._has_pending_task = False
        
        logger.debug(f"立即提交任务: task_id={task_id}")
        self._execute_task(task_id, args, kwargs)
    
    def _execute_task(self, task_id: int, args, kwargs):
        """在后台线程执行任务"""
        
        def task_wrapper():
            try:
                start_time = time.time()
                logger.debug(f"开始执行任务: task_id={task_id}")
                
                result = self._worker_func(*args, **kwargs)
                
                elapsed = time.time() - start_time
                logger.debug(f"任务执行完成: task_id={task_id}, 耗时={elapsed:.3f}秒")
                
                self._result_queue.put((task_id, result))
                
            except Exception as e:
                logger.error(f"任务执行失败: task_id={task_id}, error={e}")
                logger.error(traceback.format_exc())
                self._result_queue.put((task_id, Exception(str(e))))
        
        thread = threading.Thread(target=task_wrapper, daemon=True)
        thread.start()
    
    def is_latest_task(self, task_id: int) -> bool:
        """检查任务是否仍是最新的"""
        with self._lock:
            return task_id == self._latest_task_id
    
    def get_latest_task_id(self) -> int:
        """获取最新任务ID"""
        with self._lock:
            return self._latest_task_id
    
    def stop(self):
        """停止任务管理器"""
        with self._lock:
            if self._debounce_job_id is not None:
                try:
                    self._root.after_cancel(self._debounce_job_id)
                except Exception:
                    pass
                self._debounce_job_id = None
            
            if self._check_result_job_id is not None:
                try:
                    self._root.after_cancel(self._check_result_job_id)
                except Exception:
                    pass
                self._check_result_job_id = None


class EdgeDetectionGUI:
    def __init__(self, root: Optional[tk.Tk] = None):
        logger.info("初始化EdgeDetectionGUI...")
        
        if not check_gui_available():
            error_msg = "GUI环境不可用。请在支持图形界面的环境中运行此程序。"
            logger.error(error_msg)
            raise RuntimeError(error_msg)
        
        try:
            if root is None:
                self.root = tk.Tk()
            else:
                self.root = root
            
            self.root.title("基于OpenCV的图像边缘检测系统")
            self.root.geometry("1400x800")
            self.root.minsize(1200, 700)
            
            self.current_image: Optional[np.ndarray] = None
            self.gray_image: Optional[np.ndarray] = None
            self.denoised_image: Optional[np.ndarray] = None
            self.edge_result: Optional[np.ndarray] = None
            self.optimized_result: Optional[np.ndarray] = None
            
            self._task_manager: Optional[SmartTaskManager] = None
            
            self.preprocessor = Preprocessor(**DEFAULT_PARAMS["preprocessing"])
            self.edge_detector = EdgeDetector()
            self.edge_optimizer = EdgeOptimizer()
            self.comparison_viewer = ComparisonViewer()
            
            self.current_algorithm = tk.StringVar(value="canny")
            self.blur_method = tk.StringVar(value="gaussian")
            self.show_optimized = tk.BooleanVar(value=False)
            
            self._create_menu()
            self._create_main_layout()
            self._bind_events()
            
            self._task_manager = SmartTaskManager(
                self.root,
                self._process_image_worker,
                self._on_processing
            )
            
            logger.info("EdgeDetectionGUI初始化完成")
            
        except Exception as e:
            logger.error(f"GUI初始化失败: {type(e).__name__}: {e}")
            logger.error(traceback.format_exc())
            raise
    
    def _process_image_worker(self, 
                               image: np.ndarray,
                               blur_kernel: int,
                               blur_method: str,
                               algorithm: str,
                               params: Dict
        ttk.Label(self.param_frame, text="高阈值 (Threshold2):").pack(anchor="w", pady=(10, 0))
        self.canny_th2_var = tk.IntVar(value=DEFAULT_PARAMS["canny"]["threshold2"])
        scale2 = ttk.Scale(self.param_frame, from_=0, to=255, variable=self.canny_th2_var,
                           orient="horizontal", command=self._on_param_change)
        scale2.pack(fill="x", pady=2)
        self.canny_th2_label = ttk.Label(self.param_frame, text=f"当前值: {self.canny_th2_var.get()}")
        self.canny_th2_label.pack(anchor="w")
        
        ttk.Label(self.param_frame, text="孔径大小:").pack(anchor="w", pady=(10, 0))
        self.canny_aperture_var = tk.IntVar(value=DEFAULT_PARAMS["canny"]["apertureSize"])
        aperture_combo = ttk.Combobox(self.param_frame, textvariable=self.canny_aperture_var,
                                      values=[3, 5, 7], state="readonly", width=10)
        aperture_combo.pack(anchor="w", pady=2)
        aperture_combo.bind("<<ComboboxSelected>>", self._on_param_change)
    
    def _create_sobel_controls(self):
        ttk.Label(self.param_frame, text="卷积核大小:").pack(anchor="w")
        self.sobel_ksize_var = tk.IntVar(value=DEFAULT_PARAMS["sobel"]["ksize"])
        ksize_combo = ttk.Combobox(self.param_frame, textvariable=self.sobel_ksize_var,
                                   values=[1, 3, 5, 7], state="readonly", width=10)
        ksize_combo.pack(anchor="w", pady=2)
        ksize_combo.bind("<<ComboboxSelected>>", self._on_param_change)
        
        ttk.Label(self.param_frame, text="X方向导数:").pack(anchor="w", pady=(10, 0))
        self.sobel_dx_var = tk.IntVar(value=DEFAULT_PARAMS["sobel"]["dx"])
        dx_combo = ttk.Combobox(self.param_frame, textvariable=self.sobel_dx_var,
                                values=[0, 1, 2], state="readonly", width=10)
        dx_combo.pack(anchor="w", pady=2)
        dx_combo.bind("<<ComboboxSelected>>", self._on_param_change)
        
        ttk.Label(self.param_frame, text="Y方向导数:").pack(anchor="w", pady=(10, 0))
        self.sobel_dy_var = tk.IntVar(value=DEFAULT_PARAMS["sobel"]["dy"])
        dy_combo = ttk.Combobox(self.param_frame, textvariable=self.sobel_dy_var,
                                values=[0, 1, 2], state="readonly", width=10)
        dy_combo.pack(anchor="w", pady=2)
        dy_combo.bind("<<ComboboxSelected>>", self._on_param_change)
    
    def _create_laplacian_controls(self):
        ttk.Label(self.param_frame, text="卷积核大小:").pack(anchor="w")
        self.lap_ksize_var = tk.IntVar(value=DEFAULT_PARAMS["laplacian"]["ksize"])
        ksize_combo = ttk.Combobox(self.param_frame, textvariable=self.lap_ksize_var,
                                   values=[1, 3, 5, 7], state="readonly", width=10)
        ksize_combo.pack(anchor="w", pady=2)
        ksize_combo.bind("<<ComboboxSelected>>", self._on_param_change)
    
    def _create_optimization_controls(self, parent):
        frame = ttk.LabelFrame(parent, text="边缘优化", padding=10)
        frame.pack(fill="x", pady=5)
        
        cb = ttk.Checkbutton(frame, text="启用边缘优化", variable=self.show_optimized,
                            command=self._on_param_change)
        cb.pack(anchor="w")
        
        ttk.Label(frame, text="形态学核大小:").pack(anchor="w", pady=(10, 0))
        self.opt_kernel_var = tk.IntVar(value=DEFAULT_PARAMS["optimization"]["morph_kernel_size"])
        scale = ttk.Scale(frame, from_=1, to=15, variable=self.opt_kernel_var,
                         orient="horizontal", command=self._on_param_change)
        scale.pack(fill="x", pady=2)
        self.opt_kernel_label = ttk.Label(frame, text=f"当前值: {self.opt_kernel_var.get()}")
        self.opt_kernel_label.pack(anchor="w")
        
        ttk.Label(frame, text="最小噪声区域:").pack(anchor="w", pady=(10, 0))
        self.opt_min_area_var = tk.IntVar(value=10)
        scale2 = ttk.Scale(frame, from_=1, to=100, variable=self.opt_min_area_var,
                          orient="horizontal", command=self._on_param_change)
        scale2.pack(fill="x", pady=2)
        self.opt_min_area_label = ttk.Label(frame, text=f"当前值: {self.opt_min_area_var.get()}")
        self.opt_min_area_label.pack(anchor="w")
    
    def _create_comparison_controls(self, parent):
        frame = ttk.LabelFrame(parent, text="多算法对比", padding=10)
        frame.pack(fill="x", pady=5)
        
        ttk.Button(frame, text="显示所有算法对比", command=self._show_all_comparison).pack(fill="x", pady=5)
        
        ttk.Label(frame, text="同算法不同参数对比:").pack(anchor="w", pady=(10, 0))
        
        ttk.Button(frame, text="Canny阈值对比", command=self._show_canny_comparison).pack(fill="x", pady=2)
        ttk.Button(frame, text="Sobel核大小对比", command=self._show_sobel_comparison).pack(fill="x", pady=2)
    
    def _create_image_display(self, parent):
        try:
            notebook = ttk.Notebook(parent)
            notebook.pack(fill=tk.BOTH, expand=True)
            
            single_frame = ttk.Frame(notebook)
            notebook.add(single_frame, text="单图显示")
            
            self._create_single_view(single_frame)
            
            compare_frame = ttk.Frame(notebook)
            notebook.add(compare_frame, text="对比显示")
            
            self._create_compare_view(compare_frame)
            
            logger.debug("图像显示区域创建完成")
        except Exception as e:
            logger.error(f"创建图像显示区域时发生异常: {type(e).__name__}: {e}")
            raise
    
    def _create_single_view(self, parent):
        self.single_canvas = tk.Canvas(parent, bg="#2b2b2b", highlightthickness=0)
        self.single_canvas.pack(fill=tk.BOTH, expand=True)
        
        self.single_image_ref: Optional[ImageTk.PhotoImage] = None
        
        self.single_canvas.bind("<Configure>", self._on_canvas_resize)
    
    def _create_compare_view(self, parent):
        paned = ttk.PanedWindow(parent, orient=tk.HORIZONTAL)
        paned.pack(fill=tk.BOTH, expand=True)
        
        left_frame = ttk.Frame(paned)
        right_frame = ttk.Frame(paned)
        
        paned.add(left_frame, weight=1)
        paned.add(right_frame, weight=1)
        
        ttk.Label(left_frame, text="原始图像", font=("Arial", 10, "bold")).pack()
        self.original_canvas = tk.Canvas(left_frame, bg="#2b2b2b", highlightthickness=0)
        self.original_canvas.pack(fill=tk.BOTH, expand=True)
        self.original_image_ref: Optional[ImageTk.PhotoImage] = None
        
        ttk.Label(right_frame, text="边缘检测结果", font=("Arial", 10, "bold")).pack()
        self.result_canvas = tk.Canvas(right_frame, bg="#2b2b2b", highlightthickness=0)
        self.result_canvas.pack(fill=tk.BOTH, expand=True)
        self.result_image_ref: Optional[ImageTk.PhotoImage] = None
        
        self.original_canvas.bind("<Configure>", self._on_compare_canvas_resize)
        self.result_canvas.bind("<Configure>", self._on_compare_canvas_resize)
    
    def _bind_events(self):
        self.root.bind("<Control-o>", lambda e: self._open_image())
        self.root.bind("<Control-s>", lambda e: self._save_result())
    
    def _open_image(self):
        try:
            logger.info("打开文件对话框...")
            
            filetypes = [
                ("图像文件", "*.jpg *.jpeg *.png *.bmp"),
                ("JPEG文件", "*.jpg *.jpeg"),
                ("PNG文件", "*.png"),
                ("BMP文件", "*.bmp"),
                ("所有文件", "*.*")
            ]
            
            filepath = filedialog.askopenfilename(
                title="选择图像文件",
                filetypes=filetypes
            )
            
            if not filepath:
                logger.debug("用户取消了文件选择")
                return
            
            logger.info(f"用户选择了文件: {filepath}")
            
            valid, error_msg = validate_file_path(filepath, check_exists=True)
            if not valid:
                logger.error(f"文件路径验证失败: {error_msg}")
                messagebox.showerror("错误", f"无效的文件路径:\n{error_msg}")
                return
            
            ext = os.path.splitext(filepath)[1].lower()
            if ext not in SUPPORTED_FORMATS:
                error_msg = f"不支持的图像格式: {ext}\n支持的格式: {', '.join(SUPPORTED_FORMATS)}"
                logger.error(error_msg)
                messagebox.showerror("错误", error_msg)
                return
            
            try:
                self.current_image = self.preprocessor.read_image(filepath)
            except Exception as e:
                error_msg = f"无法读取图像文件:\n{str(e)}"
                logger.error(error_msg)
                logger.error(traceback.format_exc())
                messagebox.showerror("错误", error_msg)
                return
            
            if self.current_image is not None:
                self.file_label.config(text=os.path.basename(filepath))
                self._process_image()
                self._update_display()
                logger.info(f"图像加载成功: {filepath}")
            else:
                messagebox.showerror("错误", "无法读取图像文件")
                
        except Exception as e:
            logger.error(f"打开图像时发生异常: {type(e).__name__}: {e}")
            logger.error(traceback.format_exc())
            messagebox.showerror("错误", f"打开图像时发生错误:\n{str(e)}")
    
    def _save_result(self):
        try:
            if self.edge_result is None:
                messagebox.showwarning("警告", "没有可保存的边缘检测结果")
                return
            
            filetypes = [
                ("PNG文件", "*.png"),
                ("JPEG文件", "*.jpg *.jpeg"),
                ("BMP文件", "*.bmp")
            ]
            
            filepath = filedialog.asksaveasfilename(
                title="保存结果",
                defaultextension=".png",
                filetypes=filetypes
            )
            
            if not filepath:
                return
            
            valid, error_msg = validate_file_path(filepath, check_exists=False)
            if not valid and filepath:
                logger.warning(f"输出路径警告: {error_msg}")
            
            result_to_save = self.optimized_result if self.show_optimized.get() else self.edge_result
            
            if result_to_save is not None:
                cv2.imwrite(filepath, result_to_save)
                logger.info(f"结果已保存到: {filepath}")
                messagebox.showinfo("成功", f"结果已保存到:\n{filepath}")
            else:
                messagebox.showwarning("警告", "没有可保存的结果")
                
        except Exception as e:
            logger.error(f"保存结果时发生异常: {type(e).__name__}: {e}")
            logger.error(traceback.format_exc())
            messagebox.showerror("错误", f"保存结果时发生错误:\n{str(e)}")
    
    def _process_image(self):
        try:
            if self.current_image is None:
                logger.warning("_process_image: current_image为None")
                return
            
            valid, error_msg = validate_image(self.current_image, allow_empty=False)
            if not valid:
                logger.error(f"_process_image: 图像验证失败 - {error_msg}")
                return
            
            blur_kernel = self.blur_kernel_var.get()
            if blur_kernel % 2 == 0:
                blur_kernel += 1
            
            blur_method = self.blur_method.get()
            logger.debug(f"开始预处理: blur_method={blur_method}, kernel_size={blur_kernel}")
            
            self.gray_image, self.denoised_image = self.preprocessor.preprocess(
                self.current_image,
                blur_method=blur_method,
                kernel_size=blur_kernel
            )
            
            self._detect_edges()
            
            logger.debug("图像处理完成")
            
        except Exception as e:
            logger.error(f"处理图像时发生异常: {type(e).__name__}: {e}")
            logger.error(traceback.format_exc())
            messagebox.showerror("错误", f"处理图像时发生错误:\n{str(e)}")
    
    def _detect_edges(self):
        try:
            if self.denoised_image is None:
                logger.warning("_detect_edges: denoised_image为None")
                return
            
            valid, error_msg = validate_image(self.denoised_image, allow_empty=False)
            if not valid:
                logger.error(f"_detect_edges: 图像验证失败 - {error_msg}")
                return
            
            algorithm = self.current_algorithm.get()
            params = {}
            
            if algorithm == "canny":
                params = {
                    "threshold1": self.canny_th1_var.get(),
                    "threshold2": self.canny_th2_var.get(),
                    "apertureSize": self.canny_aperture_var.get()
                }
            elif algorithm == "sobel":
                params = {
                    "ksize": self.sobel_ksize_var.get(),
                    "dx": self.sobel_dx_var.get(),
                    "dy": self.sobel_dy_var.get()
                }
            elif algorithm == "laplacian":
                params = {
                    "ksize": self.lap_ksize_var.get()
                }
            
            logger.debug(f"开始边缘检测: algorithm={algorithm}, params={params}")
            
            self.edge_result = self.edge_detector.detect(
                self.denoised_image,
                method=algorithm,
                **params
            )
            
            if self.show_optimized.get():
                self._optimize_edges()
            
            logger.debug("边缘检测完成")
            
        except Exception as e:
            logger.error(f"边缘检测时发生异常: {type(e).__name__}: {e}")
            logger.error(traceback.format_exc())
            messagebox.showerror("错误", f"边缘检测失败:\n{str(e)}")
    
    def _optimize_edges(self):
        try:
            if self.edge_result is None:
                logger.warning("_optimize_edges: edge_result为None")
                return
            
            valid, error_msg = validate_image(self.edge_result, allow_empty=False)
            if not valid:
                logger.error(f"_optimize_edges: 图像验证失败 - {error_msg}")
                return
            
            logger.debug("开始边缘优化")
            
            self.optimized_result = self.edge_optimizer.optimize(
                self.edge_result,
                remove_noise=True,
                connect_breaks=True,
                thin_edges=False,
                min_noise_area=self.opt_min_area_var.get(),
                connect_kernel=self.opt_kernel_var.get()
            )
            
            logger.debug("边缘优化完成")
            
        except Exception as e:
            logger.error(f"边缘优化时发生异常: {type(e).__name__}: {e}")
            logger.error(traceback.format_exc())
            messagebox.showerror("错误", f"边缘优化失败:\n{str(e)}")
    
    def _update_display(self):
        try:
            self._update_single_view()
            self._update_compare_view()
        except Exception as e:
            logger.error(f"更新显示时发生异常: {type(e).__name__}: {e}")
            logger.error(traceback.format_exc())
    
    def _update_single_view(self):
        try:
            if self.current_image is None:
                return
            
            if self.show_optimized.get() and self.optimized_result is not None:
                display_image = self.optimized_result
            elif self.edge_result is not None:
                display_image = self.edge_result
            else:
                display_image = self.current_image
            
            self._display_image_on_canvas(display_image, self.single_canvas, "single")
            
        except Exception as e:
            logger.error(f"更新单图显示时发生异常: {type(e).__name__}: {e}")
    
    def _update_compare_view(self):
        try:
            if self.current_image is None:
                return
            
            self._display_image_on_canvas(self.current_image, self.original_canvas, "original")
            
            if self.show_optimized.get() and self.optimized_result is not None:
                result_image = self.optimized_result
            elif self.edge_result is not None:
                result_image = self.edge_result
            else:
                result_image = self.gray_image
            
            if result_image is not None:
                self._display_image_on_canvas(result_image, self.result_canvas, "result")
                
        except Exception as e:
            logger.error(f"更新对比显示时发生异常: {type(e).__name__}: {e}")
    
    def _safe_convert_for_display(self, image: np.ndarray) -> np.ndarray:
        """
        安全地将图像转换为适合显示的格式
        
        Args:
            image: 输入图像
        
        Returns:
            适合PIL显示的RGB格式图像
        """
        valid, error_msg = validate_image(image, allow_empty=False)
        if not valid:
            logger.error(f"_safe_convert_for_display: 图像验证失败 - {error_msg}")
            raise ValueError(error_msg)
        
        if len(image.shape) == 2:
            return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        elif len(image.shape) == 3:
            if image.shape[2] == 3:
                return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            elif image.shape[2] == 4:
                return cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA)
            else:
                return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            return image
    
    def _display_image_on_canvas(self, image: np.ndarray, canvas: tk.Canvas, canvas_type: str):
        try:
            if image is None:
                return
            
            valid, error_msg = validate_image(image, allow_empty=False)
            if not valid:
                logger.warning(f"_display_image_on_canvas: 图像验证失败 - {error_msg}")
                return
            
            canvas_width = canvas.winfo_width()
            canvas_height = canvas.winfo_height()
            
            if canvas_width < 10 or canvas_height < 10:
                return
            
            image_rgb = self._safe_convert_for_display(image)
            
            h, w = image_rgb.shape[:2]
            scale = min(canvas_width / w, canvas_height / h) * 0.95
            new_w = int(w * scale)
            new_h = int(h * scale)
            
            if new_w < 1 or new_h < 1:
                return
            
            resized = cv2.resize(image_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
            
            pil_image = Image.fromarray(resized)
            photo = ImageTk.PhotoImage(pil_image)
            
            if canvas_type == "single":
                self.single_image_ref = photo
            elif canvas_type == "original":
                self.original_image_ref = photo
            elif canvas_type == "result":
                self.result_image_ref = photo
            
            canvas.delete("all")
            canvas.create_image(
                canvas_width // 2,
                canvas_height // 2,
                anchor="center",
                image=photo
            )
            
        except Exception as e:
            logger.error(f"在画布上显示图像时发生异常: {type(e).__name__}: {e}")
            logger.error(traceback.format_exc())
    
    def _on_param_change(self, *args):
        try:
            if hasattr(self, 'blur_kernel_label'):
                self.blur_kernel_label.config(text=f"当前值: {self.blur_kernel_var.get()}")
            if hasattr(self, 'canny_th1_label'):
                self.canny_th1_label.config(text=f"当前值: {self.canny_th1_var.get()}")
            if hasattr(self, 'canny_th2_label'):
                self.canny_th2_label.config(text=f"当前值: {self.canny_th2_var.get()}")
            if hasattr(self, 'opt_kernel_label'):
                self.opt_kernel_label.config(text=f"当前值: {self.opt_kernel_var.get()}")
            if hasattr(self, 'opt_min_area_label'):
                self.opt_min_area_label.config(text=f"当前值: {self.opt_min_area_var.get()}")
            
            if self.current_image is not None:
                self._process_image()
                self._update_display()
                
        except Exception as e:
            logger.error(f"参数改变时发生异常: {type(e).__name__}: {e}")
    
    def _on_algorithm_change(self):
        try:
            self._update_param_controls()
            if self.current_image is not None:
                self._process_image()
                self._update_display()
        except Exception as e:
            logger.error(f"算法改变时发生异常: {type(e).__name__}: {e}")
    
    def _on_canvas_resize(self, event):
        try:
            if self.current_image is not None:
                self._update_single_view()
        except Exception as e:
            logger.error(f"画布调整大小时发生异常: {type(e).__name__}: {e}")
    
    def _on_compare_canvas_resize(self, event):
        try:
            if self.current_image is not None:
                self._update_compare_view()
        except Exception as e:
            logger.error(f"对比画布调整大小时发生异常: {type(e).__name__}: {e}")
    
    def _show_all_comparison(self):
        try:
            if self.current_image is None:
                messagebox.showwarning("警告", "请先加载图像")
                return
            
            valid, error_msg = validate_image(self.current_image, allow_empty=False)
            if not valid:
                messagebox.showerror("错误", f"图像无效: {error_msg}")
                return
            
            logger.info("开始显示所有算法对比")
            
            results = self.comparison_viewer.compare_all_methods(self.current_image)
            success = self.comparison_viewer.show_comparison(results, figsize=(16, 10), cols=3)
            
            if not success:
                messagebox.showinfo("提示", "无GUI环境，无法显示图像。\n请使用保存功能将结果保存到文件。")
                
        except Exception as e:
            logger.error(f"显示所有算法对比时发生异常: {type(e).__name__}: {e}")
            logger.error(traceback.format_exc())
            messagebox.showerror("错误", f"对比显示失败:\n{str(e)}")
    
    def _show_canny_comparison(self):
        try:
            if self.current_image is None:
                messagebox.showwarning("警告", "请先加载图像")
                return
            
            valid, error_msg = validate_image(self.current_image, allow_empty=False)
            if not valid:
                messagebox.showerror("错误", f"图像无效: {error_msg}")
                return
            
            logger.info("开始显示Canny参数对比")
            
            results = self.comparison_viewer.create_param_grid_comparison(
                self.current_image,
                method="canny",
                param_name="threshold1",
                param_values=[30, 50, 100, 150]
            )
            success = self.comparison_viewer.show_comparison(results, figsize=(14, 8), cols=3)
            
            if not success:
                messagebox.showinfo("提示", "无GUI环境，无法显示图像。")
                
        except Exception as e:
            logger.error(f"显示Canny对比时发生异常: {type(e).__name__}: {e}")
            logger.error(traceback.format_exc())
            messagebox.showerror("错误", f"对比显示失败:\n{str(e)}")
    
    def _show_sobel_comparison(self):
        try:
            if self.current_image is None:
                messagebox.showwarning("警告", "请先加载图像")
                return
            
            valid, error_msg = validate_image(self.current_image, allow_empty=False)
            if not valid:
                messagebox.showerror("错误", f"图像无效: {error_msg}")
                return
            
            logger.info("开始显示Sobel参数对比")
            
            results = self.comparison_viewer.create_param_grid_comparison(
                self.current_image,
                method="sobel",
                param_name="ksize",
                param_values=[1, 3, 5, 7]
            )
            success = self.comparison_viewer.show_comparison(results, figsize=(14, 8), cols=3)
            
            if not success:
                messagebox.showinfo("提示", "无GUI环境，无法显示图像。")
                
        except Exception as e:
            logger.error(f"显示Sobel对比时发生异常: {type(e).__name__}: {e}")
            logger.error(traceback.format_exc())
            messagebox.showerror("错误", f"对比显示失败:\n{str(e)}")
    
    def _show_about(self):
        try:
            messagebox.showinfo(
                "关于",
                "基于OpenCV的图像边缘检测系统\n\n"
                "版本: 2.0.0\n\n"
                "支持的算法:\n"
                "- Canny边缘检测\n"
                "- Sobel边缘检测\n"
                "- Laplacian边缘检测\n"
                "- Prewitt边缘检测\n"
                "- Roberts边缘检测\n\n"
                "支持的图像格式: JPG, PNG, BMP\n\n"
                "特性:\n"
                "- 完善的输入校验\n"
                "- 详细的异常处理\n"
                "- 颜色通道自动检测\n"
                "- GUI环境兼容性检查"
            )
        except Exception as e:
            logger.error(f"显示关于对话框时发生异常: {type(e).__name__}: {e}")
    
    def run(self):
        try:
            logger.info("启动GUI主循环...")
            self.root.mainloop()
        except Exception as e:
            logger.error(f"GUI主循环发生异常: {type(e).__name__}: {e}")
            logger.error(traceback.format_exc())
            raise


def main():
    try:
        app = EdgeDetectionGUI()
        app.run()
    except Exception as e:
        logger.error(f"程序启动失败: {type(e).__name__}: {e}")
        logger.error(traceback.format_exc())
        print(f"\n错误: {e}")
        print("\n请确保在支持图形界面的环境中运行此程序。")
        sys.exit(1)


if __name__ == "__main__":
    main()
