#!/usr/bin/env python3
"""
Logging utilities that mirror a "tee" style workflow: every message (from this process
and child processes) is captured to disk while the console only shows the messages
allowed by the configured logging level.
"""

from __future__ import annotations

import io
import logging
import re
import shlex
import subprocess
import sys
import threading
from collections.abc import Iterable
from pathlib import Path

_ANSI_ESCAPE_RE = re.compile(r"\033\[[0-9;]+m")


class _ConsoleFilter(logging.Filter):
    """Filter that optionally hides console output for specific records."""

    def filter(self, record: logging.LogRecord) -> bool:
        return not getattr(record, "skip_console", False)


class _BaseFormatter(logging.Formatter):
    """Formatter that understands our custom LogRecord attributes."""

    def _apply_common_formatting(self, message: str, record: logging.LogRecord) -> str:
        prefix = getattr(record, "prefix", "")
        if prefix:
            message = f"{prefix}{message}"

        if getattr(record, "leading_newline", False):
            message = "\n" + message

        return message


class _ConsoleFormatter(_BaseFormatter):
    """Console formatter that optionally injects ANSI color codes."""

    def __init__(self, enable_colors: bool) -> None:
        super().__init__("%(message)s")
        self.enable_colors = enable_colors

    def format(self, record: logging.LogRecord) -> str:
        message = super().format(record)
        message = self._apply_common_formatting(message, record)

        if self.enable_colors:
            color = getattr(record, "color", "")
            if color:
                message = f"{color}{message}{Logger.RESET}"

        return message


class _FileFormatter(_BaseFormatter):
    """File formatter that guarantees clean, non-ANSI output."""

    def __init__(self) -> None:
        super().__init__("%(asctime)s - %(name)s - %(levelname)s - %(message)s", datefmt="%H:%M:%S")

    def format(self, record: logging.LogRecord) -> str:
        message = super().format(record)
        message = self._apply_common_formatting(message, record)
        return _ANSI_ESCAPE_RE.sub("", message)


class _StreamTee(io.TextIOBase):
    """Duplicate writes to a secondary file object while preserving TTY behaviour."""

    def __init__(self, stream: io.TextIOBase, mirror: io.TextIOBase, lock: threading.Lock) -> None:
        self._stream = stream
        self._mirror = mirror
        self._lock = lock
        self._encoding = getattr(stream, "encoding", "utf-8")

    @property
    def encoding(self) -> str:
        return self._encoding

    def write(self, data: str | bytes) -> int:
        if not data:
            return 0

        if isinstance(data, bytes):
            text = data.decode(self.encoding, errors="replace")
        else:
            text = data

        with self._lock:
            written = self._stream.write(text)
            self._stream.flush()
            clean = _ANSI_ESCAPE_RE.sub("", text)
            self._mirror.write(clean)
            self._mirror.flush()
            return written

    def flush(self) -> None:  # pragma: no cover - passthrough
        with self._lock:
            self._stream.flush()
            self._mirror.flush()

    def isatty(self) -> bool:  # pragma: no cover - passthrough
        return bool(getattr(self._stream, "isatty", lambda: False)())

    def fileno(self) -> int:  # pragma: no cover - passthrough
        if not hasattr(self._stream, "fileno"):
            msg = "Underlying stream does not expose fileno()"
            raise OSError(msg)
        return self._stream.fileno()

    def close(self) -> None:
        # Stream tees should not close the wrapped streams. They are restored elsewhere.
        pass


class Logger:
    """
    Logger helper that multiplexes console and file output.

    Key properties:
    - All Python logging (including third party modules) is written to the log file.
    - stdout/stderr writes (print, click.echo, tracebacks, etc.) are mirrored to the log file.
    - Console visibility is controlled by the configured logging level.
    - Convenience helpers mirror the previous Logger API for minimal call-site changes.
    """

    GREEN = "\033[92m"
    RED = "\033[91m"
    YELLOW = "\033[93m"
    BLUE = "\033[94m"
    RESET = "\033[0m"

    DEFAULT_CAPTURE_LOGGERS = [
        "src.core",
        "src.core_utils",
        "src.verify",
        "src.sample",
        "openai",
        "httpcore",
        "urllib3.connectionpool",
    ]

    def __init__(self, enable_colors: bool = True, console_level: int = logging.INFO) -> None:
        self.enable_colors = enable_colors
        if not enable_colors:
            self.GREEN = self.RED = self.YELLOW = self.BLUE = self.RESET = ""

        self.console_level = console_level

        self._logger = logging.getLogger(f"logic.logger.{id(self)}")
        self._logger.setLevel(logging.DEBUG)
        self._logger.propagate = True

        self._console_handler: logging.Handler | None = None
        self._file_handler: logging.Handler | None = None

        self._original_root_level: int | None = None
        self._stdout_original = sys.stdout
        self._stderr_original = sys.stderr

        self._log_file_path: Path | None = None
        self._log_file_stream: io.TextIOBase | None = None
        self._tee_lock = threading.Lock()
        self._stdout_tee: _StreamTee | None = None
        self._stderr_tee: _StreamTee | None = None

    # --------------------------------------------------------------------- #
    # Configuration
    # --------------------------------------------------------------------- #

    def setup_file_logging(
        self,
        log_file_path: Path | str,
        *,
        console_level: int | None = None,
        file_level: int = logging.DEBUG,
        capture_stdout: bool = True,
        capture_stderr: bool = True,
        truncate: bool = False,
        capture_loggers: Iterable[str] | None = None,
    ) -> None:
        """
        Configure file + console logging.

        Args:
            log_file_path: Destination log file.
            console_level: Override console logging level.
            file_level: File logging level (default DEBUG).
            capture_stdout: Mirror stdout to the file.
            capture_stderr: Mirror stderr to the file.
            truncate: If True, start with a clean log file.
            capture_loggers: Additional logger names to force DEBUG level.
        """
        if self._file_handler is not None:
            raise RuntimeError("File logging already configured")

        self._log_file_path = Path(log_file_path)
        self._log_file_path.parent.mkdir(parents=True, exist_ok=True)

        if truncate and self._log_file_path.exists():
            self._log_file_path.write_text("", encoding="utf-8")

        self._log_file_stream = self._log_file_path.open("a", encoding="utf-8", buffering=1)

        # Configure handlers on root logger.
        root_logger = logging.getLogger()
        self._original_root_level = root_logger.level
        root_logger.setLevel(min(file_level, logging.DEBUG))

        self._file_handler = logging.FileHandler(self._log_file_path, mode="a", encoding="utf-8")
        self._file_handler.setLevel(file_level)
        self._file_handler.setFormatter(_FileFormatter())
        root_logger.addHandler(self._file_handler)

        self._console_handler = logging.StreamHandler(self._stdout_original)
        self._console_handler.setFormatter(_ConsoleFormatter(enable_colors=self.enable_colors))
        self._console_handler.addFilter(_ConsoleFilter())
        self._console_handler.setLevel(
            console_level if console_level is not None else self.console_level
        )
        root_logger.addHandler(self._console_handler)
        self.console_level = self._console_handler.level

        # Ensure important internal loggers are verbose in the file.
        loggers_to_capture = list(self.DEFAULT_CAPTURE_LOGGERS)
        if capture_loggers:
            loggers_to_capture.extend(capture_loggers)
        for logger_name in loggers_to_capture:
            logging.getLogger(logger_name).setLevel(logging.DEBUG)

        # Mirror stdout/stderr so that prints and click.echo are captured.
        if capture_stdout:
            self._stdout_tee = _StreamTee(
                self._stdout_original, self._log_file_stream, self._tee_lock
            )
            sys.stdout = self._stdout_tee
        if capture_stderr:
            self._stderr_tee = _StreamTee(
                self._stderr_original, self._log_file_stream, self._tee_lock
            )
            sys.stderr = self._stderr_tee

    def set_console_level(self, level: int) -> None:
        """Update the console verbosity at runtime."""
        if self._console_handler:
            self._console_handler.setLevel(level)
            self.console_level = level
        else:
            self.console_level = level

    # --------------------------------------------------------------------- #
    # Convenience logging methods
    # --------------------------------------------------------------------- #

    def print_step(self, msg: str) -> None:
        self._emit(logging.INFO, msg, prefix=">>> ", color=self.BLUE, leading_newline=True)

    def print_success(self, msg: str) -> None:
        self._emit(logging.INFO, msg, prefix="✓ ", color=self.GREEN)

    def print_error(self, msg: str) -> None:
        self._emit(logging.ERROR, msg, prefix="✗ ", color=self.RED)

    def print_warning(self, msg: str) -> None:
        self._emit(logging.WARNING, msg, prefix="! ", color=self.YELLOW)

    def print_info(self, msg: str) -> None:
        self._emit(logging.INFO, msg, prefix="  ", color=self.YELLOW)

    def print_debug(self, msg: str) -> None:
        self._emit(logging.DEBUG, msg, prefix="  ")

    def print(self, msg: str) -> None:
        self._emit(logging.INFO, msg)

    def log_to_file(self, msg: str, prefix: str = "") -> None:
        """Write a raw message to the log file (without console output)."""
        if not self._log_file_stream:
            return

        clean_msg = _ANSI_ESCAPE_RE.sub("", msg)
        with self._tee_lock:
            if prefix:
                clean_msg = f"{prefix}{clean_msg}"
            if not clean_msg.endswith("\n"):
                clean_msg += "\n"
            self._log_file_stream.write(clean_msg)
            self._log_file_stream.flush()

    # --------------------------------------------------------------------- #
    # Subprocess helpers
    # --------------------------------------------------------------------- #

    def run_subprocess(
        self,
        cmd: list[str],
        *,
        cwd: Path | str | None = None,
        env: dict[str, str] | None = None,
        check: bool = False,
        text: bool = True,
        log_stdout_level: int = logging.DEBUG,
        log_stderr_level: int = logging.ERROR,
        mask_values: Iterable[str] | None = None,
        description: str | None = None,
    ) -> subprocess.CompletedProcess:
        """
        Run a subprocess while streaming output into the logger.

        Args:
            cmd: Command to execute.
            cwd: Working directory for the process.
            env: Environment overrides.
            check: Raise CalledProcessError if the command fails.
            text: Capture text output (default).
            log_stdout_level: Logging level for stdout lines.
            log_stderr_level: Logging level for stderr lines.
            mask_values: Iterable of secrets to redact when logging the command.
            description: Optional step description printed before execution.
        """
        masked_cmd = self._mask_command(cmd, mask_values)
        command_display = shlex.join(masked_cmd)

        if description:
            self.print_step(description)
        self.print_info(f"Command: {command_display}")

        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(cwd) if cwd else None,
            env=env,
            text=text,
        )

        stdout_lines: list[str] = []
        stderr_lines: list[str] = []

        def _reader(stream, buffer: list[str], level: int) -> None:
            if not stream:
                return
            for line in stream:
                if text:
                    buffer.append(line)
                    self._emit(level, line.rstrip("\n"), skip_console=(level < self.console_level))
                else:
                    buffer.append(line)
                    self._emit(level, repr(line), skip_console=(level < self.console_level))

        threads = [
            threading.Thread(
                target=_reader, args=(process.stdout, stdout_lines, log_stdout_level), daemon=True
            ),
            threading.Thread(
                target=_reader, args=(process.stderr, stderr_lines, log_stderr_level), daemon=True
            ),
        ]
        for thread in threads:
            thread.start()

        returncode = process.wait()
        for thread in threads:
            thread.join()

        stdout = "".join(stdout_lines) if text else b"".join(stdout_lines)
        stderr = "".join(stderr_lines) if text else b"".join(stderr_lines)

        completed = subprocess.CompletedProcess(cmd, returncode, stdout=stdout, stderr=stderr)

        if check and returncode:
            raise subprocess.CalledProcessError(returncode, cmd, output=stdout, stderr=stderr)

        return completed

    # --------------------------------------------------------------------- #
    # Internal helpers
    # --------------------------------------------------------------------- #

    def _mask_command(self, cmd: Iterable[str], mask_values: Iterable[str] | None) -> list[str]:
        if not mask_values:
            return [str(part) for part in cmd]

        masks = [str(value) for value in mask_values if value]
        masked: list[str] = []
        for part in cmd:
            part_str = str(part)
            for secret in masks:
                if secret:
                    part_str = part_str.replace(secret, "<hidden>")
            masked.append(part_str)
        return masked

    def _emit(
        self,
        level: int,
        message: str,
        *,
        prefix: str = "",
        color: str = "",
        leading_newline: bool = False,
        skip_console: bool = False,
    ) -> None:
        if self._console_handler is None:
            # Logger not yet configured: fall back to plain prints.
            prefix_text = prefix if prefix else ""
            colored_prefix = prefix_text
            colored_message = message
            if self.enable_colors and color:
                colored_prefix = f"{color}{prefix_text}{self.RESET}"
                colored_message = f"{color}{message}{self.RESET}"
            text = f"{colored_prefix}{colored_message}" if prefix else colored_message
            if leading_newline:
                text = "\n" + text
            print(text)
            return

        extra = {
            "prefix": prefix,
            "color": color if self.enable_colors else "",
            "leading_newline": leading_newline,
            "skip_console": skip_console,
        }
        self._logger.log(level, message, extra=extra)

    # --------------------------------------------------------------------- #
    # Teardown
    # --------------------------------------------------------------------- #

    def close(self) -> None:
        """Tear down handlers and restore stdout/stderr."""
        root_logger = logging.getLogger()

        if self._console_handler:
            root_logger.removeHandler(self._console_handler)
            self._console_handler = None

        if self._file_handler:
            root_logger.removeHandler(self._file_handler)
            self._file_handler.close()
            self._file_handler = None

        if self._original_root_level is not None:
            root_logger.setLevel(self._original_root_level)

        if self._stdout_tee:
            sys.stdout = self._stdout_original
            self._stdout_tee = None
        if self._stderr_tee:
            sys.stderr = self._stderr_original
            self._stderr_tee = None

        if self._log_file_stream:
            self._log_file_stream.flush()
            self._log_file_stream.close()
            self._log_file_stream = None

    def __enter__(self) -> Logger:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        self.close()
        return False
