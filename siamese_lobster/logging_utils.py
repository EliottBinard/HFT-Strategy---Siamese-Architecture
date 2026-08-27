from __future__ import annotations

from datetime import datetime
from pathlib import Path


class RunLogger:
    """Append timestamped run messages to disk and optionally echo them to the console."""

    def __init__(self, log_path: str | Path, echo: bool = True) -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.echo = echo
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(f"\n===== Run started {datetime.now().isoformat(timespec='seconds')} =====\n")

    def _write(self, message: str, echo: bool) -> None:
        text = str(message).rstrip("\n")
        if not text:
            return

        timestamp = datetime.now().isoformat(timespec="seconds")
        lines = text.splitlines()
        with self.log_path.open("a", encoding="utf-8") as handle:
            for line in lines:
                handle.write(f"[{timestamp}] {line}\n")

        if echo:
            print(text)

    def log(self, message: str) -> None:
        self._write(message, echo=self.echo)

    def file_only(self, message: str) -> None:
        self._write(message, echo=False)

