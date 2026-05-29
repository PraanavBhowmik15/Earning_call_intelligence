"""Audio downloader using yt-dlp.

Supports YouTube and most webcast platforms (Brightcove, Vimeo, Wistia, etc.).
Corporate webcasts that use proprietary players without a public stream URL
may not be downloadable; yt-dlp will raise a clear error in that case.

Requires: yt-dlp (pip install yt-dlp) and ffmpeg on PATH.
"""
from __future__ import annotations

from pathlib import Path


class AudioDownloader:
    """Download earnings call audio from a URL and save it as an MP3."""

    def __init__(self, output_dir: Path | None = None) -> None:
        if output_dir is None:
            from config import AUDIO_DIR
            output_dir = AUDIO_DIR
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ public

    def download(self, url: str, stem: str, force: bool = False) -> Path:
        """Download audio from *url*, save as ``{stem}.mp3``, return the path.

        Skips the download if the file already exists unless *force* is True.
        """
        out_path = self.output_dir / f"{stem}.mp3"
        if out_path.exists() and not force:
            return out_path

        ydl = self._make_ydl(str(self.output_dir / f"{stem}.%(ext)s"))
        with ydl:
            ydl.download([url])

        if not out_path.exists():
            raise RuntimeError(
                f"yt-dlp finished but {out_path} was not created. "
                "Check that ffmpeg is on PATH (needed for audio extraction)."
            )
        return out_path

    def get_title(self, url: str) -> str:
        """Fetch the video/stream title without downloading."""
        try:
            from yt_dlp import YoutubeDL
        except ImportError:
            return ""
        opts = {"quiet": True, "no_warnings": True, "skip_download": True}
        with YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=False)
        return (info or {}).get("title", "")

    # ----------------------------------------------------------------- private

    @staticmethod
    def _make_ydl(outtmpl: str):
        try:
            from yt_dlp import YoutubeDL
        except ImportError as exc:
            raise RuntimeError(
                "yt-dlp is not installed. Run: pip install yt-dlp"
            ) from exc

        opts = {
            "format": "bestaudio/best",
            "postprocessors": [
                {
                    "key": "FFmpegExtractAudio",
                    "preferredcodec": "mp3",
                    "preferredquality": "128",
                }
            ],
            "outtmpl": outtmpl,
            "quiet": False,
            "no_warnings": False,
        }
        return YoutubeDL(opts)
