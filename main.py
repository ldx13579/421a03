import sys
import os
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import logger, check_gui_available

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
    print("  4. 支持参数实时调整和预览")
    print("  5. 边缘结果优化：去噪、连接断点")
    print("  6. 多算法效果同屏对比展示")
    print()
    print("=" * 60)
    print("正在检查运行环境...")
    print("=" * 60)
    
    try:
        gui_available = check_gui_available()
        if not gui_available:
            print("\n警告: 未检测到GUI环境。")
            print("此程序需要图形界面环境才能运行。")
            print("\n请在以下环境中运行:")
            print("  - Windows 桌面环境")
            print("  - Linux 桌面环境 (如 GNOME, KDE)")
            print("  - macOS 桌面环境")
            print("  - 带有 X11 转发的 SSH 连接")
            print()
            sys.exit(1)
        
        print("[OK] GUI环境检查通过")
        
        from modules.gui import EdgeDetectionGUI
        
        print("正在启动GUI界面...")
        print("=" * 60)
        
        app = EdgeDetectionGUI()
        app.run()
        
    except ImportError as e:
        error_msg = f"缺少必要的依赖库: {e}"
        logger.error(error_msg)
        print(f"\n错误: {error_msg}")
        print("\n请安装必要的依赖库:")
        print("  pip install -r requirements.txt")
        print()
        sys.exit(1)
        
    except RuntimeError as e:
        logger.error(f"运行时错误: {e}")
        print(f"\n错误: {e}")
        print()
        sys.exit(1)
        
    except Exception as e:
        logger.error(f"程序启动失败: {type(e).__name__}: {e}")
        logger.error(traceback.format_exc())
        print(f"\n错误: {type(e).__name__}: {e}")
        print("\n详细错误信息已记录到日志。")
        print()
        sys.exit(1)

if __name__ == "__main__":
    main()
