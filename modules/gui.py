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
from concurrent.futures import Future


class TaskCancelledException(Exception):
    """任务被取消时抛出的异常"""
    pass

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


class CancellableTaskManager:
    """
    可取消的智能任务管理器 - 解决以下问题：
    1. 防抖延迟，只在用户停止操作后提交任务
    2. 单一工作线程，避免线程数无限增长
    3. 真正的任务取消机制：新任务提交时立即取消旧任务
    4. 任务执行期间可检查取消状态，提前退出
    5. 只保留最新任务，旧任务结果自动丢弃
    """
    
    DEBOUNCE_DELAY_MS = 200
    MAX_WORKERS = 1
    
    def __init__(self, root: tk.Tk, worker_func: Callable, result_callback: Callable):
        """
        Args:
            root: Tkinter根窗口
            worker_func: 后台执行的函数 (func(is_cancelled, *args, **kwargs) -> result)
                         第一个参数是检查取消状态的回调函数
            result_callback: 结果回调函数 (callback(task_id, result) -> None)
        """
        self._root = root
        self._worker_func = worker_func
        self._result_callback = result_callback
        
        self._lock = threading.Lock()
        
        self._debounce_job_id: Optional[str] = None
        self._latest_task_id = 0
        self._executing_task_id: Optional[int] = None
        
        self._worker_thread: Optional[threading.Thread] = None
        self._worker_running = False
        self._new_task_event = threading.Event()
        self._stop_event = threading.Event()
        self._cancel_event = threading.Event()
        
        self._pending_args: Tuple = ()
        self._pending_kwargs: Dict = {}
        
        self._result_queue = queue.Queue()
        self._check_result_job_id: Optional[str] = None
        
        self._start_worker_loop()
        self._start_result_checker()
        
        logger.info(f"CancellableTaskManager 初始化完成，工作线程数限制: {self.MAX_WORKERS}")
    
    def _is_cancelled(self, task_id: int) -> bool:
        """
        检查指定任务是否已被取消
        工作函数可以通过回调调用此方法
        """
        with self._lock:
            if task_id != self._latest_task_id:
                return True
            if self._cancel_event.is_set():
                return True
            return False
    
    def _start_worker_loop(self):
        """启动单一工作线程循环"""
        
        def worker_loop():
            logger.debug("工作线程已启动")
            self._worker_running = True
            
            while not self._stop_event.is_set():
                try:
                    self._new_task_event.wait(timeout=0.1)
                    
                    if self._stop_event.is_set():
                        break
                    
                    if not self._new_task_event.is_set():
                        continue
                    
                    self._new_task_event.clear()
                    
                    with self._lock:
                        task_id = self._executing_task_id
                        args = self._pending_args
                        kwargs = self._pending_kwargs
                        self._cancel_event.clear()
                    
                    if task_id is None:
                        continue
                    
                    try:
                        start_time = time.time()
                        logger.debug(f"工作线程开始执行任务: task_id={task_id}")
                        
                        is_cancelled_callback = lambda: self._is_cancelled(task_id)
                        
                        result = self._worker_func(is_cancelled_callback, *args, **kwargs)
                        
                        elapsed = time.time() - start_time
                        logger.debug(f"工作线程完成任务: task_id={task_id}, 耗时={elapsed:.3f}秒")
                        
                        with self._lock:
                            is_latest = (task_id == self._latest_task_id)
                            is_cancelled = self._cancel_event.is_set()
                        
                        if is_latest and not is_cancelled:
                            logger.debug(f"任务 {task_id} 是最新任务，提交结果")
                            self._result_queue.put((task_id, result))
                        else:
                            logger.debug(f"任务 {task_id} 已过时或被取消，丢弃结果 (最新任务: {self._latest_task_id})")
                            
                    except TaskCancelledException:
                        logger.debug(f"任务 {task_id} 被主动取消，提前退出")
                        
                    except Exception as e:
                        logger.error(f"工作线程执行任务失败: task_id={task_id}, error={e}")
                        logger.error(traceback.format_exc())
                        
                        with self._lock:
                            is_latest = (task_id == self._latest_task_id)
                        
                        if is_latest:
                            self._result_queue.put((task_id, Exception(str(e))))
                        
                except Exception as e:
                    logger.error(f"工作线程循环异常: {e}")
                    logger.error(traceback.format_exc())
            
            self._worker_running = False
            logger.debug("工作线程已停止")
        
        self._worker_thread = threading.Thread(target=worker_loop, daemon=True)
        self._worker_thread.start()
    
    def _start_result_checker(self):
        """启动结果检查定时器"""
        
        def check_results():
            while True:
                try:
                    task_id, result = self._result_queue.get_nowait()
                    
                    with self._lock:
                        is_latest = (task_id == self._latest_task_id)
                    
                    if is_latest:
                        logger.debug(f"处理最新任务结果: task_id={task_id}")
                        self._root.after(0, lambda: self._result_callback(task_id, result))
                    else:
                        logger.debug(f"忽略过时任务结果: task_id={task_id}")
                        
                except queue.Empty:
                    break
            
            self._check_result_job_id = self._root.after(50, check_results)
        
        check_results()
    
    def _cancel_current_task(self):
        """
        取消当前正在执行的任务
        1. 设置取消事件
        2. 工作函数在检查点会检测到并抛出 TaskCancelledException
        """
        with self._lock:
            if self._executing_task_id is not None:
                logger.debug(f"取消当前任务: task_id={self._executing_task_id}")
                self._cancel_event.set()
    
    def _submit_to_worker(self, task_id: int, args: Tuple, kwargs: Dict):
        """
        将任务提交给工作线程
        关键改进：
        1. 先取消当前正在执行的任务
        2. 更新最新任务ID
        3. 通知工作线程有新任务
        """
        self._cancel_current_task()
        
        with self._lock:
            self._executing_task_id = task_id
            self._pending_args = args
            self._pending_kwargs = kwargs
            self._latest_task_id = task_id
            self._cancel_event.clear()
        
        logger.debug(f"任务 {task_id} 已提交到工作线程，通知工作线程...")
        self._new_task_event.set()
    
    def submit(self, *args, **kwargs):
        """
        提交任务（带防抖）
        连续快速调用会被合并，只执行最后一次
        关键改进：
        1. 防抖期间的任务不会提交到工作线程
        2. 只有防抖结束后才会真正提交
        3. 用户快速操作时不会触发多次任务
        """
        with self._lock:
            if self._debounce_job_id is not None:
                try:
                    self._root.after_cancel(self._debounce_job_id)
                except Exception:
                    pass
                self._debounce_job_id = None
            
            def delayed_submit():
                with self._lock:
                    self._debounce_job_id = None
                    self._latest_task_id += 1
                    task_id = self._latest_task_id
                
                logger.debug(f"防抖延迟后提交任务: task_id={task_id}")
                self._submit_to_worker(task_id, args, kwargs)
            
            self._debounce_job_id = self._root.after(self.DEBOUNCE_DELAY_MS, delayed_submit)
            
            logger.debug(f"防抖任务已调度，延迟 {self.DEBOUNCE_DELAY_MS}ms 后执行")
    
    def submit_immediate(self, *args, **kwargs):
        """
        立即提交任务（不带防抖）
        用于打开图像等需要立即执行的操作
        """
        with self._lock:
            if self._debounce_job_id is not None:
                try:
                    self._root.after_cancel(self._debounce_job_id)
                except Exception:
                    pass
                self._debounce_job_id = None
            
            self._latest_task_id += 1
            task_id = self._latest_task_id
        
        logger.debug(f"立即提交任务: task_id={task_id}")
        self._submit_to_worker(task_id, args, kwargs)
    
    def is_latest_task(self, task_id: int) -> bool:
        """检查任务是否仍是最新的"""
        with self._lock:
            return task_id == self._latest_task_id
    
    def get_latest_task_id(self) -> int:
        """获取最新任务ID"""
        with self._lock:
            return self._latest_task_id
    
    def get_pending_task_count(self) -> int:
        """获取队列中待处理的任务数（始终为0，因为只保留最新任务）"""
        return 0
    
    def stop(self):
        """停止任务管理器"""
        self._stop_event.set()
        self._cancel_event.set()
        self._new_task_event.set()
        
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
        
        logger.info("CancellableTaskManager 已停止")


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
            
            self._task_manager: Optional[CancellableTaskManager] = None
            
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
            
            self._task_manager = CancellableTaskManager(
                self.root,
                self._process_image_worker,
                self._on_processing_complete
            )
            
            logger.info("EdgeDetectionGUI初始化完成")
            
        except Exception as e:
            logger.error(f"GUI初始化失败: {type(e).__name__}: {e}")
            logger.error(traceback.format_exc())
            raise
    
    def _process_image_worker(self,
                               is_cancelled: Callable[[], bool],
                               image: np.ndarray,
                               blur_kernel: int,
                               blur_method: str,
                               algorithm: str,
                               params: Dict,
                               enable_optimization: bool,
                               opt_kernel: int,
                               opt_min_area: int) -> Dict[str, Any]:
        """
        后台线程执行图像处理（支持取消）
        
        Args:
            is_cancelled: 检查任务是否被取消的回调函数
            其他参数: 图像处理参数
        """
        try:
            start_time = time.time()
            logger.debug("开始后台图像处理...")
            
            if is_cancelled():
                raise TaskCancelledException()
            
            gray, denoised = self.preprocessor.preprocess(
                image,
                blur_method=blur_method,
                kernel_size=blur_kernel
            )
            
            if is_cancelled():
                raise TaskCancelledException()
            
            edge_result = self.edge_detector.detect(
                denoised,
                method=algorithm,
                **params
            )
            
            if is_cancelled():
                raise TaskCancelledException()
            
            optimized_result = None
            if enable_optimization:
                try:
                    optimized_result = self.edge_optimizer.optimize(
                        edge_result,
                        remove_noise=True,
                        connect_breaks=True,
                        thin_edges=False,
                        min_noise_area=opt_min_area,
                        connect_kernel=opt_kernel
                    )
                except Exception as e:
                    logger.warning(f"边缘优化失败: {e}，将使用未优化的结果")
            
            if is_cancelled():
                raise TaskCancelledException()
            
            elapsed = time.time() - start_time
            logger.debug(f"后台图像处理完成，耗时: {elapsed:.3f}秒")
            
            return {
                "gray": gray,
                "denoised": denoised,
                "edge_result": edge_result,
                "optimized_result": optimized_result
            }
            
        except TaskCancelledException:
            logger.debug("图像处理任务被取消")
            raise
            
        except Exception as e:
            logger.error(f"后台图像处理失败: {e}")
            raise
    
    def _on_processing_complete(self, task_id: int, result: Any):
        """
        图像处理完成后的回调函数
        """
        try:
            if isinstance(result, Exception):
                logger.error(f"任务处理失败: {result}")
                messagebox.showerror("错误", f"图像处理失败:\n{str(result)}")
                return
            
            if result is None:
                logger.warning("处理结果为空")
                return
            
            if "gray" in result:
                self.gray_image = result["gray"]
            if "denoised" in result:
                self.denoised_image = result["denoised"]
            if "edge_result" in result:
                self.edge_result = result["edge_result"]
            if "optimized_result" in result:
                self.optimized_result = result["optimized_result"]
            
            self._update_display()
            
        except Exception as e:
            logger.error(f"处理结果时发生错误: {e}")
            logger.error(traceback.format_exc())
    
    def _create_menu(self):
        try:
            menubar = tk.Menu(self.root)
            self.root.config(menu=menubar)
            
            file_menu = tk.Menu(menubar, tearoff=0)
            menubar.add_cascade(label="文件", menu=file_menu)
            file_menu.add_command(label="打开图像", command=self._open_image)
            file_menu.add_separator()
            file_menu.add_command(label="保存结果", command=self._save_result)
            file_menu.add_separator()
            file_menu.add_command(label="退出", command=self.root.quit)
            
            help_menu = tk.Menu(menubar, tearoff=0)
            menubar.add_cascade(label="帮助", menu=help_menu)
            help_menu.add_command(label="关于", command=self._show_about)
            
            logger.debug("菜单创建完成")
        except Exception as e:
            logger.error(f"创建菜单时发生异常: {type(e).__name__}: {e}")
    
    def _create_main_layout(self):
        try:
            main_frame = ttk.Frame(self.root, padding=10)
            main_frame.pack(fill=tk.BOTH, expand=True)
            
            left_panel = ttk.Frame(main_frame, width=350)
            left_panel.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
            left_panel.pack_propagate(False)
            
            self._create_control_panel(left_panel)
            
            right_panel = ttk.Frame(main_frame)
            right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
            
            self._create_image_display(right_panel)
            
            logger.debug("主布局创建完成")
        except Exception as e:
            logger.error(f"创建主布局时发生异常: {type(e).__name__}: {e}")
            raise
    
    def _create_control_panel(self, parent):
        try:
            canvas = tk.Canvas(parent, highlightthickness=0)
            scrollbar = ttk.Scrollbar(parent, orient="vertical", command=canvas.yview)
            scrollable_frame = ttk.Frame(canvas)
            
            scrollable_frame.bind(
                "<Configure>",
                lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
            )
            
            canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
            canvas.configure(yscrollcommand=scrollbar.set)
            
            canvas.pack(side="left", fill="both", expand=True)
            scrollbar.pack(side="right", fill="y")
            
            self._create_file_controls(scrollable_frame)
            
            ttk.Separator(scrollable_frame, orient="horizontal").pack(fill="x", pady=15)
            
            self._create_preprocessing_controls(scrollable_frame)
            
            ttk.Separator(scrollable_frame, orient="horizontal").pack(fill="x", pady=15)
            
            self._create_algorithm_controls(scrollable_frame)
            
            ttk.Separator(scrollable_frame, orient="horizontal").pack(fill="x", pady=15)
            
            self._create_optimization_controls(scrollable_frame)
            
            ttk.Separator(scrollable_frame, orient="horizontal").pack(fill="x", pady=15)
            
            self._create_comparison_controls(scrollable_frame)
            
            logger.debug("控制面板创建完成")
        except Exception as e:
            logger.error(f"创建控制面板时发生异常: {type(e).__name__}: {e}")
            raise
    
    def _create_file_controls(self, parent):
        frame = ttk.LabelFrame(parent, text="文件操作", padding=10)
        frame.pack(fill="x", pady=5)
        
        ttk.Button(frame, text="打开图像", command=self._open_image).pack(fill="x", pady=5)
        ttk.Button(frame, text="保存结果", command=self._save_result).pack(fill="x", pady=5)
        
        self.file_label = ttk.Label(frame, text="未加载图像", wraplength=300)
        self.file_label.pack(fill="x", pady=5)
    
    def _create_preprocessing_controls(self, parent):
        frame = ttk.LabelFrame(parent, text="预处理设置", padding=10)
        frame.pack(fill="x", pady=5)
        
        ttk.Label(frame, text="去噪方法:").pack(anchor="w")
        blur_combo = ttk.Combobox(frame, textvariable=self.blur_method, 
                                   values=["gaussian", "median", "bilateral"],
                                   state="readonly", width=20)
        blur_combo.pack(fill="x", pady=5)
        blur_combo.bind("<<ComboboxSelected>>", self._on_param_change)
        
        ttk.Label(frame, text="卷积核大小:").pack(anchor="w")
        self.blur_kernel_var = tk.IntVar(value=DEFAULT_PARAMS["preprocessing"]["blur_kernel"])
        blur_scale = ttk.Scale(frame, from_=1, to=31, variable=self.blur_kernel_var,
                               orient="horizontal", command=self._on_param_change)
        blur_scale.pack(fill="x", pady=5)
        self.blur_kernel_label = ttk.Label(frame, text=f"当前值: {self.blur_kernel_var.get()}")
        self.blur_kernel_label.pack(anchor="w")
    
    def _create_algorithm_controls(self, parent):
        frame = ttk.LabelFrame(parent, text="边缘检测算法", padding=10)
        frame.pack(fill="x", pady=5)
        
        algorithms = [
            ("Canny (推荐)", "canny"),
            ("Sobel", "sobel"),
            ("Laplacian", "laplacian"),
            ("Prewitt", "prewitt"),
            ("Roberts", "roberts")
        ]
        
        for text, value in algorithms:
            rb = ttk.Radiobutton(frame, text=text, value=value, 
                                 variable=self.current_algorithm,
                                 command=self._on_algorithm_change)
            rb.pack(anchor="w", pady=2)
        
        ttk.Separator(frame, orient="horizontal").pack(fill="x", pady=10)
        
        self.param_frame = ttk.Frame(frame)
        self.param_frame.pack(fill="x")
        
        self._update_param_controls()
    
    def _update_param_controls(self):
        try:
            for widget in self.param_frame.winfo_children():
                widget.destroy()
            
            algorithm = self.current_algorithm.get()
            logger.debug(f"更新参数控件: algorithm={algorithm}")
            
            if algorithm == "canny":
                self._create_canny_controls()
            elif algorithm == "sobel":
                self._create_sobel_controls()
            elif algorithm == "laplacian":
                self._create_laplacian_controls()
            else:
                self._create_no_param_controls(algorithm)
                
        except Exception as e:
            logger.error(f"更新参数控件时发生异常: {type(e).__name__}: {e}")
    
    def _create_no_param_controls(self, algorithm: str):
        """为无参数的算法创建提示"""
        label = ttk.Label(self.param_frame, 
                          text=f"{algorithm.capitalize()} 算法\n无需额外参数设置",
                          font=("Arial", 10, "italic"),
                          foreground="gray")
        label.pack(pady=20)
    
    def _create_canny_controls(self):
        ttk.Label(self.param_frame, text="低阈值 (Threshold1):").pack(anchor="w")
        self.canny_th1_var = tk.IntVar(value=DEFAULT_PARAMS["canny"]["threshold1"])
        scale1 = ttk.Scale(self.param_frame, from_=0, to=255, variable=self.canny_th1_var,
                           orient="horizontal", command=self._on_param_change)
        scale1.pack(fill="x", pady=2)
        self.canny_th1_label = ttk.Label(self.param_frame, text=f"当前值: {self.canny_th1_var.get()}")
        self.canny_th1_label.pack(anchor="w")
        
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
        
        warning_label = ttk.Label(self.param_frame, 
                                   text="注意: dx和dy不能同时为0",
                                   font=("Arial", 9),
                                   foreground="red")
        warning_label.pack(anchor="w", pady=(10, 0))
    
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
                self._process_image_async(immediate=True)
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
    
    def _process_image_async(self, immediate: bool = False):
        """
        异步处理图像（使用改进的任务管理器）
        
        关键改进：
        1. 使用单一工作线程，避免线程数增长
        2. 防抖延迟：用户快速操作时只执行最后一次
        3. 只保留最新任务，旧任务结果自动丢弃
        4. 工作线程执行前会检查是否是最新任务
        
        Args:
            immediate: 是否立即执行（不带防抖），用于打开图像等重要操作
        """
        try:
            if self.current_image is None:
                logger.warning("_process_image_async: current_image为None")
                return
            
            valid, error_msg = validate_image(self.current_image, allow_empty=False)
            if not valid:
                logger.error(f"_process_image_async: 图像验证失败 - {error_msg}")
                return
            
            blur_kernel = self.blur_kernel_var.get()
            if blur_kernel % 2 == 0:
                blur_kernel += 1
            
            blur_method = self.blur_method.get()
            algorithm = self.current_algorithm.get()
            
            params = {}
            if algorithm == "canny":
                params = {
                    "threshold1": self.canny_th1_var.get(),
                    "threshold2": self.canny_th2_var.get(),
                    "apertureSize": self.canny_aperture_var.get()
                }
            elif algorithm == "sobel":
                dx = self.sobel_dx_var.get()
                dy = self.sobel_dy_var.get()
                
                if dx == 0 and dy == 0:
                    logger.warning("Sobel: dx和dy同时为0，已自动设置dx=1, dy=1")
                    dx, dy = 1, 1
                
                params = {
                    "ksize": self.sobel_ksize_var.get(),
                    "dx": dx,
                    "dy": dy
                }
            elif algorithm == "laplacian":
                params = {
                    "ksize": self.lap_ksize_var.get()
                }
            
            if self._task_manager:
                if immediate:
                    self._task_manager.submit_immediate(
                        self.current_image,
                        blur_kernel,
                        blur_method,
                        algorithm,
                        params,
                        self.show_optimized.get(),
                        self.opt_kernel_var.get(),
                        self.opt_min_area_var.get()
                    )
                else:
                    self._task_manager.submit(
                        self.current_image,
                        blur_kernel,
                        blur_method,
                        algorithm,
                        params,
                        self.show_optimized.get(),
                        self.opt_kernel_var.get(),
                        self.opt_min_area_var.get()
                    )
            
        except Exception as e:
            logger.error(f"异步处理图像时发生异常: {type(e).__name__}: {e}")
            logger.error(traceback.format_exc())
    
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
        """
        参数改变时的处理函数
        使用防抖延迟，避免用户快速拖动滑块时触发多次处理
        """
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
                self._process_image_async(immediate=False)
                
        except Exception as e:
            logger.error(f"参数改变时发生异常: {type(e).__name__}: {e}")
    
    def _on_algorithm_change(self):
        try:
            self._update_param_controls()
            if self.current_image is not None:
                self._process_image_async(immediate=True)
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
                "版本: 4.0.0\n\n"
                "支持的算法:\n"
                "- Canny边缘检测 (推荐)\n"
                "- Sobel边缘检测\n"
                "- Laplacian边缘检测\n"
                "- Prewitt边缘检测\n"
                "- Roberts边缘检测\n\n"
                "支持的图像格式: JPG, PNG, BMP\n\n"
                "特性:\n"
                "- 完善的输入校验\n"
                "- 详细的异常处理\n"
                "- 颜色通道自动检测\n"
                "- GUI环境兼容性检查\n"
                "- 单一工作线程，界面流畅\n"
                "- 参数调整防抖 (200ms)\n"
                "- 真正的任务取消机制\n"
                "- 旧任务可被主动中断\n"
                "- 只保留最新任务结果"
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
