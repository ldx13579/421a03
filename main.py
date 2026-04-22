import sys
import os
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

REQUIRED_MODULES = {
    "cv2": "opencv-python",
    "numpy": "numpy",
    "PIL": "Pillow",
    "matplotlib": "matplotlib",
}

def check_dependencies() -> list:
    """
    检查所有必需的依赖库是否已安装
    
    Returns:
        缺失的依赖库列表
    """
    missing = []
    
    for module_name, package_name in REQUIRED_MODULES.items():
        try:
            __import__(module_name)
        except ImportError:
            missing.append(package_name)
    
    try:
        import tkinter
    except ImportError:
        missing.append("tkinter (通常随Python一起安装，可能需要单独安装)")
    
    return missing


def main():
    print("=" * 60)
    print("基于OpenCV的图像边缘检测系统")
    print("=" * 60)
    print()
    print("功能特性:")
    print("  1. 支持 JPG、PNG、BMP 格式图像读取")
    print("  2. 支持灰度化、多种去噪方法（高斯、中值、双边）")
    print("  3. 实现多种边缘检测算法:")
    print("     - Sobel")
    print("     - Laplacian")
    print("     - Canny")
    print("     - Prewitt")
    print("     - Roberts")
    print("  4. 支持参数实时调整和预览（带防抖）")
    print("  5. 边缘结果优化：去噪、连接断点")
    print("  6. 多算法效果同屏对比展示")
    print("  7. 多线程处理，界面流畅不卡顿")
    print()
    print("=" * 60)
    print("正在检查依赖库...")
    print("=" * 60)
    
    missing_modules = check_dependencies()
    
    if missing_modules:
        print("\n错误: 缺少以下必需的依赖库:")
        for module in missing_modules:
            print(f"  - {module}")
        
        print("\n请运行以下命令安装依赖:")
        print("  pip install -r requirements.txt")
        print()
        
        install_command = "pip install " + " ".join(
            [m for m in missing_modules if "tkinter" not in m]
        )
        if install_command != "pip install ":
            print(f"或者直接运行:")
            print(f"  {install_command}")
            print()
        
        if "tkinter" in str(missing_modules):
            print("注意: tkinter 是Python的标准库，通常随Python一起安装。")
            print("如果缺少tkinter，请尝试重新安装Python并确保勾选了tcl/tk选项。")
            print()
        
        sys.exit(1)
    
    print("[OK] 所有依赖库检查通过")
    print()
    print("=" * 60)
    print("正在检查运行环境...")
    print("=" * 60)
    
    try:
        from config import logger, check_gui_available
        
        gui_available = check_gui_available()
        if not gui_available:
            print("\n错误: 未检测到GUI环境。")
            print("此程序需要图形界面环境才能运行。")
            print("\n请在以下环境中运行:")
            print("  - Windows 桌面环境")
            print("  - Linux 桌面环境 (如 GNOME, KDE)")
            print("  - macOS 桌面环境")
            print("  - 带有 X11 转发的 SSH 连接")
            print()
            sys.exit(1)
        
        print("[OK] GUI环境检查通过")
        
        print("正在启动GUI界面...")
        print("=" * 60)
        
        from modules.gui import EdgeDetectionGUI
        
        app = EdgeDetectionGUI()
        app.run()
        
    except ImportError as e:
        error_msg = f"导入模块失败: {e}"
        print(f"\n错误: {error_msg}")
        
        module_name = str(e).split()[-1].strip("'\"")
        if module_name in REQUIRED_MODULES:
            print(f"\n缺少模块: {module_name}")
            print(f"请运行: pip install {REQUIRED_MODULES[module_name]}")
        else:
            print(f"\n无法确定缺失的模块。")
            print("请确保已安装所有依赖: pip install -r requirements.txt")
        
        print()
        logger = None
        try:
            from config import logger as log
            log.error(f"ImportError: {e}")
        except:
            pass
        
        sys.exit(1)
        
    except RuntimeError as e:
        from config import logger
        logger.error(f"运行时错误: {e}")
        print(f"\n错误: {e}")
        print()
        sys.exit(1)
        
    except Exception as e:
        try:
            from config import logger
            logger.error(f"程序启动失败: {type(e).__name__}: {e}")
            logger.error(traceback.format_exc())
        except:
            pass
        
        print(f"\n错误: {type(e).__name__}: {e}")
        print("\n详细错误信息已记录到日志。")
        print()
        sys.exit(1)


if __name__ == "__main__":
    main()
