"""
Main window for XRD Phase Matching — file browser + tool tabs workspace.
"""

import subprocess
from pathlib import Path

from PyQt5.QtCore import QThread, Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QMainWindow, QStatusBar, QToolBar, QAction, QFileDialog,
    QMessageBox, QApplication, QProgressDialog,
)
from PyQt5.QtGui import QKeySequence

from .session import AnalysisSession
from .workspace import AnalysisWorkspace
from .dialogs.settings_dialog import SettingsDialog
from .theme import (
    apply_theme, get_current_mode, add_theme_listener,
)


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent


class _GitUpdateWorker(QThread):
    """Fetch/pull from origin and report how many files changed."""

    finished_ok = pyqtSignal(str)  # user-facing summary
    failed = pyqtSignal(str)

    def run(self):
        root = _project_root()
        try:
            def _git(*args: str) -> subprocess.CompletedProcess:
                return subprocess.run(
                    ["git", *args],
                    cwd=str(root),
                    capture_output=True,
                    text=True,
                    timeout=120,
                )

            if not (root / ".git").exists():
                self.failed.emit(
                    "This install is not a git checkout, so updates cannot be "
                    "pulled automatically."
                )
                return

            before = _git("rev-parse", "HEAD")
            if before.returncode != 0:
                self.failed.emit(before.stderr.strip() or "Could not read current revision.")
                return
            before_sha = before.stdout.strip()

            fetch = _git("fetch", "origin")
            if fetch.returncode != 0:
                self.failed.emit(
                    fetch.stderr.strip()
                    or "git fetch failed. Check your network connection."
                )
                return

            upstream = _git("rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}")
            if upstream.returncode != 0:
                # Fall back to origin/main or origin/master
                for branch in ("origin/main", "origin/master"):
                    probe = _git("rev-parse", "--verify", branch)
                    if probe.returncode == 0:
                        remote_ref = branch
                        break
                else:
                    self.failed.emit(
                        "No upstream branch is configured. "
                        "Set upstream with: git branch -u origin/main"
                    )
                    return
            else:
                remote_ref = upstream.stdout.strip()

            ahead_behind = _git("rev-list", "--left-right", "--count", f"HEAD...{remote_ref}")
            if ahead_behind.returncode != 0:
                self.failed.emit(ahead_behind.stderr.strip() or "Could not compare to remote.")
                return
            parts = ahead_behind.stdout.strip().split()
            behind = int(parts[1]) if len(parts) == 2 else 0

            if behind == 0:
                self.finished_ok.emit("You're up to date. No files were updated.")
                return

            # Prefer merge pull so local uncommitted edits are not discarded
            pull = _git("pull", "--ff-only", "origin")
            if pull.returncode != 0:
                # Retry without --ff-only if the remote was specified via @{u}
                pull = _git("pull", "--ff-only")
            if pull.returncode != 0:
                detail = (pull.stderr or pull.stdout or "").strip()
                self.failed.emit(
                    "Updates are available but could not be applied with a "
                    "fast-forward pull (local changes may conflict).\n\n"
                    f"{detail}"
                )
                return

            after = _git("rev-parse", "HEAD")
            after_sha = after.stdout.strip() if after.returncode == 0 else ""

            changed = _git("diff", "--name-only", f"{before_sha}..{after_sha}")
            names = [
                line.strip()
                for line in (changed.stdout or "").splitlines()
                if line.strip()
            ]
            n = len(names)
            preview = "\n".join(f"  • {name}" for name in names[:12])
            more = f"\n  …and {n - 12} more" if n > 12 else ""
            self.finished_ok.emit(
                f"Updated {n} file{'s' if n != 1 else ''} "
                f"({behind} commit{'s' if behind != 1 else ''} pulled).\n\n"
                f"{preview}{more}"
            )
        except subprocess.TimeoutExpired:
            self.failed.emit("Timed out while contacting the remote repository.")
        except Exception as exc:
            self.failed.emit(str(exc))


class XRDMainWindow(QMainWindow):
    """Main application window hosting the analysis workspace."""

    def __init__(self):
        super().__init__()
        self.session = AnalysisSession(self)
        self.settings_dialog = None
        self._update_worker = None
        self._update_progress = None
        self.init_ui()
        self.setup_menus()
        self.setup_toolbar()
        self.setup_statusbar()
        add_theme_listener(self.on_theme_changed)

    def init_ui(self):
        self.setWindowTitle("XRD Phase Matcher")
        self.setGeometry(80, 60, 1440, 920)

        self.workspace = AnalysisWorkspace(self.session)
        self.setCentralWidget(self.workspace)
        self.workspace.set_status_callback(self._show_status)

    def _show_status(self, message: str):
        if hasattr(self, "status_bar"):
            self.status_bar.showMessage(message)

    def setup_menus(self):
        menubar = self.menuBar()
        # Keep File / Tools / Help inside the window. On macOS the native
        # menubar lives under "Python" at the top of the screen and is easy
        # to miss when running from Anaconda / a script.
        menubar.setNativeMenuBar(False)

        file_menu = menubar.addMenu("&File")
        open_folder_action = QAction("Open &Folder…", self)
        open_folder_action.setShortcut("Ctrl+Shift+O")
        open_folder_action.triggered.connect(self.open_folder)
        file_menu.addAction(open_folder_action)

        open_action = QAction("&Open Pattern...", self)
        open_action.setShortcut(QKeySequence.StandardKey.Open)
        open_action.triggered.connect(self.open_pattern)
        file_menu.addAction(open_action)

        save_action = QAction("&Save Results...", self)
        save_action.setShortcut(QKeySequence.StandardKey.Save)
        save_action.triggered.connect(self.save_results)
        file_menu.addAction(save_action)

        file_menu.addSeparator()
        exit_action = QAction("E&xit", self)
        exit_action.setShortcut(QKeySequence.StandardKey.Quit)
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

        tools_menu = menubar.addMenu("&Tools")
        peak_action = QAction("&Find Peaks", self)
        peak_action.triggered.connect(self.workspace.find_peaks)
        tools_menu.addAction(peak_action)

        identify_action = QAction("&Phases (Search / Match)", self)
        identify_action.triggered.connect(lambda: self.workspace.show_bottom_tab("phases"))
        tools_menu.addAction(identify_action)

        quant_action = QAction("&Quant Analysis…", self)
        quant_action.triggered.connect(self.workspace.open_quant)
        tools_menu.addAction(quant_action)

        tools_menu.addSeparator()
        db_action = QAction("&Database…", self)
        db_action.triggered.connect(self.workspace.open_database)
        tools_menu.addAction(db_action)

        setup_db_action = QAction("Set Up &Database…", self)
        setup_db_action.triggered.connect(self.workspace.open_database_setup)
        tools_menu.addAction(setup_db_action)

        settings_action = QAction("&Settings…", self)
        settings_action.triggered.connect(self.open_settings)
        tools_menu.addAction(settings_action)

        help_menu = menubar.addMenu("&Help")
        update_action = QAction("Check for &Updates…", self)
        update_action.triggered.connect(self.check_for_updates)
        help_menu.addAction(update_action)
        help_menu.addSeparator()
        about_action = QAction("&About", self)
        about_action.triggered.connect(self.show_about)
        help_menu.addAction(about_action)

    def setup_toolbar(self):
        toolbar = QToolBar("Main")
        toolbar.setMovable(False)
        self.addToolBar(toolbar)

        settings_action = QAction("Settings", self)
        settings_action.setToolTip("Application settings (theme and more)")
        settings_action.triggered.connect(self.open_settings)
        toolbar.addAction(settings_action)

        toolbar.addSeparator()
        db_action = QAction("Database", self)
        db_action.setToolTip("Browse and manage the local diffraction database")
        db_action.triggered.connect(self.workspace.open_database)
        toolbar.addAction(db_action)

    def apply_theme_mode(self, mode: str):
        apply_theme(QApplication.instance(), mode)

    def on_theme_changed(self, mode: str):
        if hasattr(self, "workspace"):
            self.workspace.on_theme_changed(mode)

    def setup_statusbar(self):
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("Ready — open a folder and select a pattern")

    def open_folder(self):
        self.workspace.open_folder()

    def open_pattern(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Diffraction Pattern",
            self.workspace.file_browser.folder() or "",
            "Data files (*.xy *.xye *.chi *.xml *.txt *.dat *.csv);;All files (*.*)",
        )
        if file_path:
            self.workspace.open_pattern_file(file_path)
            self.status_bar.showMessage(f"Loaded pattern: {file_path}")

    def save_results(self):
        matches = self.session.matched_phases
        if not matches:
            QMessageBox.information(self, "No Results", "No matching results to save yet.")
            return
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Save Results", "", "Text files (*.txt);;CSV files (*.csv);;All files (*.*)"
        )
        if not file_path:
            return
        try:
            with open(file_path, "w") as f:
                f.write("Phase\tScore\tCoverage\tMatches\n")
                for r in matches:
                    phase = r.get("phase", r)
                    name = phase.get("mineral", "Unknown")
                    score = r.get("combined_score", r.get("match_score", 0))
                    cov = r.get("coverage", 0)
                    n = len(r.get("matches", []))
                    f.write(f"{name}\t{score:.4f}\t{cov}\t{n}\n")
            self.status_bar.showMessage(f"Results saved: {file_path}")
        except Exception as e:
            QMessageBox.critical(self, "Save Error", str(e))

    def open_settings(self):
        if self.settings_dialog is None:
            self.settings_dialog = SettingsDialog(self)
            self.settings_dialog.theme_changed.connect(self.apply_theme_mode)
        self.settings_dialog.sync_theme_combo(get_current_mode())
        self.settings_dialog.show()
        self.settings_dialog.raise_()
        self.settings_dialog.activateWindow()

    def check_for_updates(self):
        if self._update_worker is not None and self._update_worker.isRunning():
            return

        self._update_progress = QProgressDialog(
            "Checking for updates…", None, 0, 0, self
        )
        self._update_progress.setWindowTitle("Check for Updates")
        self._update_progress.setWindowModality(Qt.WindowModal)
        self._update_progress.setMinimumDuration(0)
        self._update_progress.setCancelButton(None)
        self._update_progress.show()

        self._update_worker = _GitUpdateWorker(self)
        self._update_worker.finished_ok.connect(self._on_update_finished)
        self._update_worker.failed.connect(self._on_update_failed)
        self._update_worker.start()
        self.status_bar.showMessage("Checking for updates…")

    def _close_update_progress(self):
        if self._update_progress is not None:
            self._update_progress.close()
            self._update_progress = None

    def _on_update_finished(self, summary: str):
        self._close_update_progress()
        self.status_bar.showMessage("Update check finished")
        QMessageBox.information(self, "Check for Updates", summary)

    def _on_update_failed(self, message: str):
        self._close_update_progress()
        self.status_bar.showMessage("Update check failed")
        QMessageBox.warning(self, "Check for Updates", message)

    def show_about(self):
        QMessageBox.about(
            self,
            "About XRD Phase Matcher",
            """<h3>XRD Phase Matcher</h3>
            <p>XRD phase identification and quantitative analysis</p>
            <ul>
            <li>Browse folders and load diffraction patterns</li>
            <li>Background, peak finding, and phase matching</li>
            <li>Le Bail refinement: Quant plot plus Parameters window for controls</li>
            <li>Local CIF database management</li>
            </ul>
            <p>Built with PyQt5 and scientific Python libraries</p>""",
        )
