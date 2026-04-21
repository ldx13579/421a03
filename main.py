from modules.gui import EdgeDetectionGUI
import sys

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
    print("正在启动GUI界面...")
    print("=" * 60)
    
    try:
        app = EdgeDetectionGUI()
        app.run()
    except Exception as e:
        print(f"启动失败: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
