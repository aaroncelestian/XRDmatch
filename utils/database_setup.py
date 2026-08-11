"""
First-time local database setup helpers.

Checks what is already on disk, downloads AMCSD bulk archives when needed,
and reports a simple status the setup walkthrough can display.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Tuple

# Official AMCSD bulk downloads (updated periodically by RRUFF).
# Prefer www.rruff.net — the Arizona geo host often times out.
AMCSD_DOWNLOAD_PAGE = "https://www.rruff.net/AMS/zipped_files/"
AMCSD_DIF_ZIP_URLS = (
    "https://www.rruff.net/AMS/zipped_files/dif.zip",
    "https://rruff.geo.arizona.edu/AMS/zipped_files/dif.zip",
)
AMCSD_CIF_ZIP_URLS = (
    "https://www.rruff.net/AMS/zipped_files/cif.zip",
    "https://rruff.geo.arizona.edu/AMS/zipped_files/cif.zip",
)
# Back-compat aliases (primary mirror)
AMCSD_DIF_ZIP_URL = AMCSD_DIF_ZIP_URLS[0]
AMCSD_CIF_ZIP_URL = AMCSD_CIF_ZIP_URLS[0]

DEFAULT_INDEX_NAME = "xrd_search_index_0.020_5_90.pkl"


def project_data_dir() -> Path:
    """Project ``data/`` directory (created on demand)."""
    base = Path(__file__).resolve().parent.parent / "data"
    base.mkdir(parents=True, exist_ok=True)
    return base


def _format_size(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 ** 2:
        return f"{num_bytes / 1024:.0f} KB"
    if num_bytes < 1024 ** 3:
        return f"{num_bytes / (1024 ** 2):.1f} MB"
    return f"{num_bytes / (1024 ** 3):.2f} GB"


def find_dif_sources(data_dir: Optional[Path] = None) -> List[Path]:
    """Local DIF sources the importer can use, preferred order."""
    root = data_dir or project_data_dir()
    candidates = [
        root / "difdata.dif",
        root / "difdata.txt",
        root / "dif.zip",
    ]
    return [p for p in candidates if p.is_file() and p.stat().st_size > 0]


def preferred_dif_source(data_dir: Optional[Path] = None) -> Optional[Path]:
    found = find_dif_sources(data_dir)
    return found[0] if found else None


def index_path(data_dir: Optional[Path] = None) -> Path:
    return (data_dir or project_data_dir()) / DEFAULT_INDEX_NAME


def cif_archive_path(data_dir: Optional[Path] = None) -> Path:
    return (data_dir or project_data_dir()) / "cif.zip"


@dataclass
class SetupStatus:
    """Snapshot of first-time setup progress."""

    dif_path: Optional[Path]
    dif_ready: bool
    dif_detail: str

    mineral_count: int
    pattern_count: int
    database_ready: bool
    database_detail: str

    index_ready: bool
    index_detail: str

    cif_ready: bool
    cif_detail: str

    @property
    def required_complete(self) -> bool:
        return self.dif_ready and self.database_ready and self.index_ready

    @property
    def fully_complete(self) -> bool:
        return self.required_complete and self.cif_ready


def get_setup_status(db_manager=None, data_dir: Optional[Path] = None) -> SetupStatus:
    """Inspect disk + database and return a walkthrough-friendly status."""
    root = data_dir or project_data_dir()

    dif = preferred_dif_source(root)
    if dif is not None:
        dif_ready = True
        dif_detail = f"Found {dif.name} ({_format_size(dif.stat().st_size)})"
    else:
        dif_ready = False
        dif_detail = (
            "Missing — will download dif.zip from AMCSD "
            f"({AMCSD_DOWNLOAD_PAGE})"
        )

    mineral_count = 0
    pattern_count = 0
    if db_manager is not None:
        try:
            stats = db_manager.get_database_stats()
            mineral_count = int(stats.get("total_minerals", 0) or 0)
            dstats = db_manager.get_diffraction_statistics()
            pattern_count = int(dstats.get("total_patterns", 0) or 0)
        except Exception as exc:
            return SetupStatus(
                dif_path=dif,
                dif_ready=dif_ready,
                dif_detail=dif_detail,
                mineral_count=0,
                pattern_count=0,
                database_ready=False,
                database_detail=f"Database error: {exc}",
                index_ready=False,
                index_detail="Unavailable until the database is readable",
                cif_ready=False,
                cif_detail="",
            )

    database_ready = mineral_count > 0 and pattern_count > 0
    if database_ready:
        database_detail = f"{mineral_count:,} minerals, {pattern_count:,} patterns"
    elif mineral_count > 0:
        database_detail = (
            f"{mineral_count:,} minerals but no diffraction patterns — re-import DIF data"
        )
    else:
        database_detail = "Empty — import AMCSD DIF data to populate it"

    idx = index_path(root)
    if idx.is_file() and idx.stat().st_size > 0:
        index_ready = True
        index_detail = f"Ready ({_format_size(idx.stat().st_size)})"
    else:
        index_ready = False
        index_detail = "Not built — required for fast Phases search"

    cif = cif_archive_path(root)
    if cif.is_file() and cif.stat().st_size > 0:
        cif_ready = True
        cif_detail = f"Found cif.zip ({_format_size(cif.stat().st_size)})"
    else:
        cif_ready = False
        cif_detail = "Optional — structure viewing only (not used for patterns)"

    return SetupStatus(
        dif_path=dif,
        dif_ready=dif_ready,
        dif_detail=dif_detail,
        mineral_count=mineral_count,
        pattern_count=pattern_count,
        database_ready=database_ready,
        database_detail=database_detail,
        index_ready=index_ready,
        index_detail=index_detail,
        cif_ready=cif_ready,
        cif_detail=cif_detail,
    )


def download_file(
    url: str,
    dest: Path,
    progress_callback: Optional[Callable[[int], None]] = None,
    status_callback: Optional[Callable[[str], None]] = None,
    chunk_size: int = 1024 * 256,
) -> Path:
    """
    Download ``url`` to ``dest`` with optional 0–100 progress updates.

    Writes to a temporary ``.partial`` file and renames on success.
    """
    import requests

    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_suffix(dest.suffix + ".partial")

    if status_callback:
        status_callback(f"Downloading {dest.name}…")

    with requests.get(url, stream=True, timeout=120) as response:
        response.raise_for_status()
        total = int(response.headers.get("Content-Length") or 0)
        written = 0
        with open(partial, "wb") as out:
            for chunk in response.iter_content(chunk_size=chunk_size):
                if not chunk:
                    continue
                out.write(chunk)
                written += len(chunk)
                if progress_callback and total > 0:
                    progress_callback(min(100, int(written * 100 / total)))

    if dest.exists():
        dest.unlink()
    partial.rename(dest)

    if progress_callback:
        progress_callback(100)
    if status_callback:
        status_callback(f"Downloaded {dest.name} ({_format_size(dest.stat().st_size)})")
    return dest


def download_file_with_fallback(
    urls: Tuple[str, ...],
    dest: Path,
    progress_callback: Optional[Callable[[int], None]] = None,
    status_callback: Optional[Callable[[str], None]] = None,
) -> Path:
    """Try each URL in order; raise a combined error if all fail."""
    errors: List[str] = []
    for i, url in enumerate(urls):
        try:
            if status_callback and i > 0:
                status_callback(f"Primary mirror failed — trying fallback…")
            return download_file(
                url,
                dest,
                progress_callback=progress_callback,
                status_callback=status_callback,
            )
        except Exception as exc:
            errors.append(f"{url}: {exc}")
            partial = Path(dest).with_suffix(Path(dest).suffix + ".partial")
            if partial.is_file():
                try:
                    partial.unlink()
                except OSError:
                    pass

    detail = "\n".join(errors) if errors else "no URLs provided"
    raise RuntimeError(
        f"Could not download {Path(dest).name} from any AMCSD mirror.\n\n{detail}"
    )


def ensure_dif_archive(
    data_dir: Optional[Path] = None,
    progress_callback: Optional[Callable[[int], None]] = None,
    status_callback: Optional[Callable[[str], None]] = None,
) -> Path:
    """Return a usable DIF source, downloading dif.zip when nothing local exists."""
    root = data_dir or project_data_dir()
    existing = preferred_dif_source(root)
    if existing is not None:
        if status_callback:
            status_callback(f"Using existing {existing.name}")
        return existing

    dest = root / "dif.zip"
    return download_file_with_fallback(
        AMCSD_DIF_ZIP_URLS,
        dest,
        progress_callback=progress_callback,
        status_callback=status_callback,
    )


def ensure_cif_archive(
    data_dir: Optional[Path] = None,
    progress_callback: Optional[Callable[[int], None]] = None,
    status_callback: Optional[Callable[[str], None]] = None,
) -> Path:
    """Return cif.zip, downloading when missing."""
    root = data_dir or project_data_dir()
    dest = cif_archive_path(root)
    if dest.is_file() and dest.stat().st_size > 0:
        if status_callback:
            status_callback(f"Using existing {dest.name}")
        return dest
    return download_file_with_fallback(
        AMCSD_CIF_ZIP_URLS,
        dest,
        progress_callback=progress_callback,
        status_callback=status_callback,
    )


def next_incomplete_step(status: SetupStatus, include_cif: bool = True) -> Tuple[int, str]:
    """Return (1-based step number, short instruction) for the next incomplete step."""
    if not status.dif_ready:
        return (
            1,
            "Download AMCSD DIF data (automatic) or locate an existing difdata.dif / dif.zip.",
        )
    if not status.database_ready:
        return (2, "Import the DIF archive into the local SQLite database.")
    if not status.index_ready:
        return (3, "Build the ultra-fast search index used by the Phases tab.")
    if include_cif and not status.cif_ready:
        return (
            4,
            "Download the CIF archive for structure viewing (optional; does not add patterns).",
        )
    return (0, "Setup is complete. You can close this window.")
