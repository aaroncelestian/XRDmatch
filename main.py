#!/usr/bin/env python3
"""
XRD Phase Matching Program
A GUI application for X-ray diffraction phase matching using AMCSD database
"""

import os
import sys

# Cap BLAS/OpenMP pools before numpy/OpenBLAS load. Nested parallel LU from a
# Qt worker thread has blown the stack on many-core Macs (SIGSEGV in
# dgetrf_parallel). Must run before the gui imports pull numpy in.
from utils.blas_threads import configure_process_blas_threads
configure_process_blas_threads(1)

from PyQt5.QtGui import QIcon
from PyQt5.QtWidgets import QApplication
from gui.main_window import XRDMainWindow
from gui.theme import apply_theme
from gui import display_settings


def main():
    """Main entry point for the XRD Phase Matching application"""
    app = QApplication(sys.argv)
    app.setApplicationName("XRD Phase Matcher")
    app.setApplicationVersion("1.0.0")
    app.setOrganizationName("XRD Tools")

    icon_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "assets", "xrdmatch_icon.png")
    if os.path.isfile(icon_path):
        app.setWindowIcon(QIcon(icon_path))

    app.setStyle('Fusion')
    apply_theme(app)  # Light / Dark from QSettings
    display_settings.load_saved()  # grid / legend / error bars / widths

    window = XRDMainWindow()
    window.show()

    sys.exit(app.exec())


if __name__ == '__main__':
    main()
