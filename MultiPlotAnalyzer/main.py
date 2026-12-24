"""
主入口文件 - 程序启动入口
"""
import sys
import os

base_dir = os.path.dirname(os.path.abspath(__file__))
if base_dir not in sys.path:
    sys.path.insert(0, base_dir)

from PyQt5.QtWidgets import QApplication
from PyQt5.QtCore import Qt

from ui import MainWindow


def main():
    """程序主入口"""
    if sys.platform == 'win32':
        try:
            import ctypes
            app_id = "StupidMoonlight.MultiPlotAnalyzer.v2.3.0"
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(app_id)
        except Exception:
            pass

    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()