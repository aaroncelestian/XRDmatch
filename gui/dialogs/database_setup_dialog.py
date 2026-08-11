"""Guided first-time local database setup dialog."""

from __future__ import annotations

import traceback
import webbrowser
from pathlib import Path

from PyQt5.QtCore import Qt, QThread, QTimer, pyqtSignal
from PyQt5.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from utils.database_setup import (
    AMCSD_DOWNLOAD_PAGE,
    SetupStatus,
    ensure_cif_archive,
    ensure_dif_archive,
    get_setup_status,
    next_incomplete_step,
    preferred_dif_source,
    project_data_dir,
)


class _SetupWorker(QThread):
    """Runs download → import → index → optional CIF download off the UI thread."""

    progress = pyqtSignal(int)
    status = pyqtSignal(str)
    step_done = pyqtSignal()
    finished_ok = pyqtSignal(str)
    failed = pyqtSignal(str)

    def __init__(
        self,
        db_manager,
        include_cif: bool = True,
        force_reimport: bool = False,
        dif_path: str = None,
        parent=None,
    ):
        super().__init__(parent)
        self.db_manager = db_manager
        self.include_cif = include_cif
        self.force_reimport = force_reimport
        self.dif_path = dif_path
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def run(self):
        try:
            data_dir = project_data_dir()

            # 1. DIF source
            if self.dif_path and Path(self.dif_path).is_file():
                dif_path = Path(self.dif_path)
                self.status.emit(f"Using {dif_path.name}")
            else:
                self.status.emit("Checking for AMCSD DIF data…")
                dif_path = ensure_dif_archive(
                    data_dir,
                    progress_callback=self.progress.emit,
                    status_callback=self.status.emit,
                )
            if self._cancel:
                self.failed.emit("Cancelled.")
                return
            self.step_done.emit()

            # 2. Import
            status = get_setup_status(self.db_manager, data_dir)
            if self.force_reimport or not status.database_ready:
                self.status.emit(f"Importing patterns from {dif_path.name}…")
                self.progress.emit(0)

                def _import_progress(pct):
                    self.progress.emit(pct)
                    if pct % 10 == 0:
                        self.status.emit(
                            f"Importing patterns from {dif_path.name}… {pct}%"
                        )

                imported = self.db_manager.bulk_import_amcsd_dif(
                    str(dif_path),
                    progress_callback=_import_progress,
                )
                if self._cancel:
                    self.failed.emit("Cancelled.")
                    return
                # RIR values are in the same DIF blocks; refresh after import
                self.status.emit("Updating RIR / density values…")
                try:
                    self.db_manager.update_rir_from_dif(
                        str(dif_path),
                        progress_callback=self.progress.emit,
                    )
                except Exception as exc:
                    print(f"RIR update skipped: {exc}")
                self.status.emit(
                    f"Import finished ({imported:,} new patterns)."
                    if imported
                    else "Import finished (no new patterns; may already be loaded)."
                )
            else:
                self.status.emit(
                    f"Database already populated "
                    f"({status.mineral_count:,} minerals) — skipping import."
                )
                self.progress.emit(100)
            self.step_done.emit()

            if self._cancel:
                self.failed.emit("Cancelled.")
                return

            # 3. Search index
            status = get_setup_status(self.db_manager, data_dir)
            if not status.index_ready or self.force_reimport:
                self.status.emit("Building search index (this can take a few minutes)…")
                self.progress.emit(0)
                from utils.fast_pattern_search import FastPatternSearchEngine

                engine = FastPatternSearchEngine(self.db_manager.db_path)
                ok = engine.build_search_index(
                    grid_resolution=0.02,
                    force_rebuild=True,
                )
                if not ok:
                    self.failed.emit(
                        "Search index build failed. Check the console for details."
                    )
                    return
                self.progress.emit(100)
                self.status.emit("Search index ready.")
            else:
                self.status.emit("Search index already present — skipping.")
                self.progress.emit(100)
            self.step_done.emit()

            if self._cancel:
                self.failed.emit("Cancelled.")
                return

            # 4. Optional CIF archive
            if self.include_cif:
                status = get_setup_status(self.db_manager, data_dir)
                if not status.cif_ready:
                    self.status.emit("Downloading CIF archive…")
                    ensure_cif_archive(
                        data_dir,
                        progress_callback=self.progress.emit,
                        status_callback=self.status.emit,
                    )
                else:
                    self.status.emit("CIF archive already present — skipping.")
                    self.progress.emit(100)
            self.step_done.emit()

            final = get_setup_status(self.db_manager, data_dir)
            if final.required_complete:
                msg = (
                    f"Setup complete.\n\n"
                    f"{final.mineral_count:,} minerals, "
                    f"{final.pattern_count:,} patterns.\n"
                    f"You can search phases in the Phases tab."
                )
                self.finished_ok.emit(msg)
            else:
                step, instruction = next_incomplete_step(final, self.include_cif)
                self.failed.emit(
                    f"Setup did not finish (stopped at step {step}).\n\n{instruction}"
                )
        except Exception as exc:
            traceback.print_exc()
            self.failed.emit(str(exc))


class _StepRow(QWidget):
    def __init__(self, number: int, title: str, parent=None):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 2)
        layout.setSpacing(10)

        self.marker = QLabel("○")
        self.marker.setFixedWidth(22)
        self.marker.setAlignment(Qt.AlignTop | Qt.AlignHCenter)
        layout.addWidget(self.marker)

        text_col = QVBoxLayout()
        text_col.setSpacing(1)
        self.title = QLabel(f"{number}. {title}")
        self.detail = QLabel("")
        self.detail.setObjectName("mutedLabel")
        self.detail.setWordWrap(True)
        text_col.addWidget(self.title)
        text_col.addWidget(self.detail)
        layout.addLayout(text_col, 1)

    def set_state(self, done: bool, detail: str, current: bool = False):
        if done:
            self.marker.setText("✓")
            self.marker.setStyleSheet("color: #2A7A4B; font-weight: bold;")
        elif current:
            self.marker.setText("→")
            self.marker.setStyleSheet("color: #1B6B7A; font-weight: bold;")
        else:
            self.marker.setText("○")
            self.marker.setStyleSheet("")
        self.detail.setText(detail)


class DatabaseSetupDialog(QDialog):
    """Walkthrough that auto-checks setup steps and can run them automatically."""

    setup_finished = pyqtSignal()

    def __init__(self, db_manager, parent=None):
        super().__init__(parent)
        self.db_manager = db_manager
        self.worker = None
        self._manual_dif_path = None

        self.setWindowTitle("Set Up Local Database")
        self.setMinimumWidth(520)
        self.resize(560, 480)

        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        intro = QLabel(
            "Build the local AMCSD diffraction database used for phase search.\n"
            "Automatic setup downloads the AMCSD archives, imports DIF patterns, "
            "and builds the search index.\n"
            "DIF supplies the search patterns; CIF supplies indexed reflections "
            "and mineral details."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        self.step_dif = _StepRow(1, "Download AMCSD DIF data (search patterns)")
        self.step_db = _StepRow(2, "Import DIF into local database")
        self.step_index = _StepRow(3, "Build search index")
        self.step_cif = _StepRow(4, "Download CIF archive (indexed reflections + details)")
        for row in (self.step_dif, self.step_db, self.step_index, self.step_cif):
            layout.addWidget(row)

        self.next_label = QLabel("")
        self.next_label.setWordWrap(True)
        self.next_label.setObjectName("mutedLabel")
        layout.addWidget(self.next_label)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        layout.addWidget(self.progress)

        self.status_label = QLabel("Ready.")
        self.status_label.setObjectName("mutedLabel")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        self.include_cif = QCheckBox("Also download CIF archive (indexed reflections + details)")
        self.include_cif.setChecked(True)
        self.include_cif.setToolTip(
            "Downloads cif.zip for indexed reflection lists used in matching/\n"
            "refinement, plus mineral details by AMCSD id."
        )
        layout.addWidget(self.include_cif)

        btn_row = QHBoxLayout()
        self.run_btn = QPushButton("Run Automatic Setup")
        self.run_btn.setObjectName("primaryButton")
        self.run_btn.clicked.connect(self.start_automatic_setup)
        btn_row.addWidget(self.run_btn)

        self.locate_btn = QPushButton("Locate DIF…")
        self.locate_btn.setToolTip(
            "Point at an existing difdata.dif or dif.zip instead of downloading"
        )
        self.locate_btn.clicked.connect(self.locate_dif)
        btn_row.addWidget(self.locate_btn)

        self.open_page_btn = QPushButton("Open AMCSD Downloads")
        self.open_page_btn.clicked.connect(
            lambda: webbrowser.open(AMCSD_DOWNLOAD_PAGE)
        )
        btn_row.addWidget(self.open_page_btn)
        btn_row.addStretch()
        layout.addLayout(btn_row)

        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        close_btn = buttons.button(QDialogButtonBox.Close)
        if close_btn:
            close_btn.clicked.connect(self.reject)
        layout.addWidget(buttons)

        self._refresh_timer = QTimer(self)
        self._refresh_timer.setInterval(1500)
        self._refresh_timer.timeout.connect(self.refresh_status)
        self._refresh_timer.start()
        self.refresh_status()

    def closeEvent(self, event):
        if self.worker and self.worker.isRunning():
            reply = QMessageBox.question(
                self,
                "Setup In Progress",
                "Database setup is still running. Cancel and close?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if reply != QMessageBox.Yes:
                event.ignore()
                return
            self.worker.cancel()
            self.worker.wait(2000)
        self._refresh_timer.stop()
        super().closeEvent(event)

    def refresh_status(self):
        status = get_setup_status(self.db_manager)
        current_step, instruction = next_incomplete_step(
            status, include_cif=self.include_cif.isChecked()
        )

        self.step_dif.set_state(
            status.dif_ready, status.dif_detail, current=current_step == 1
        )
        self.step_db.set_state(
            status.database_ready, status.database_detail, current=current_step == 2
        )
        self.step_index.set_state(
            status.index_ready, status.index_detail, current=current_step == 3
        )
        self.step_cif.set_state(
            status.cif_ready, status.cif_detail, current=current_step == 4
        )

        if status.required_complete and (
            status.cif_ready or not self.include_cif.isChecked()
        ):
            self.next_label.setText("All steps complete.")
            self.run_btn.setText("Re-run Setup")
        elif status.required_complete:
            self.next_label.setText(f"Next: {instruction}")
            self.run_btn.setText("Finish Optional Steps")
        else:
            self.next_label.setText(f"Next: {instruction}")
            self.run_btn.setText("Run Automatic Setup")

        # Keep a manually chosen DIF path visible even before copy into data/
        if self._manual_dif_path and not status.dif_ready:
            self.step_dif.set_state(
                False,
                f"Will use {Path(self._manual_dif_path).name}",
                current=current_step == 1,
            )

    def locate_dif(self):
        start = str(project_data_dir())
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select AMCSD DIF File or Zip",
            start,
            "DIF / Zip (*.dif *.txt *.zip);;All Files (*)",
        )
        if not path:
            return
        self._manual_dif_path = path
        self.status_label.setText(f"Will use {Path(path).name} for import.")
        self.refresh_status()

    def start_automatic_setup(self):
        if self.worker and self.worker.isRunning():
            return

        status = get_setup_status(self.db_manager)
        force = False
        if status.database_ready and status.index_ready:
            reply = QMessageBox.question(
                self,
                "Database Already Set Up",
                "The local database and search index already look ready.\n\n"
                "Re-run setup anyway? Import will skip existing minerals; "
                "the search index will be rebuilt.",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if reply != QMessageBox.Yes:
                return
            force = True

        dif_path = self._manual_dif_path
        if not dif_path:
            existing = preferred_dif_source()
            if existing is not None:
                dif_path = str(existing)

        self._set_busy(True)
        self.progress.setValue(0)
        self.status_label.setText("Starting automatic setup…")

        self.worker = _SetupWorker(
            self.db_manager,
            include_cif=self.include_cif.isChecked(),
            force_reimport=force,
            dif_path=dif_path,
            parent=self,
        )
        self.worker.progress.connect(self.progress.setValue)
        self.worker.status.connect(self.status_label.setText)
        self.worker.step_done.connect(self.refresh_status)
        self.worker.finished_ok.connect(self._on_finished_ok)
        self.worker.failed.connect(self._on_failed)
        self.worker.start()

    def _set_busy(self, busy: bool):
        self.run_btn.setEnabled(not busy)
        self.locate_btn.setEnabled(not busy)
        self.open_page_btn.setEnabled(not busy)
        self.include_cif.setEnabled(not busy)
        if busy:
            self._refresh_timer.stop()
        else:
            self._refresh_timer.start()

    def _on_finished_ok(self, message: str):
        self._set_busy(False)
        self.refresh_status()
        self.setup_finished.emit()
        QMessageBox.information(self, "Setup Complete", message)

    def _on_failed(self, message: str):
        self._set_busy(False)
        self.refresh_status()
        if message == "Cancelled.":
            self.status_label.setText("Setup cancelled.")
            return
        self.status_label.setText("Setup failed.")
        QMessageBox.warning(
            self,
            "Setup Incomplete",
            f"{message}\n\n"
            "If the download failed, use “Open AMCSD Downloads” or "
            "“Locate DIF…” and run setup again.",
        )
