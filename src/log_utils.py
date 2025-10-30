#!/usr/bin/env python3
"""
Logging utilities for capturing all debug output to files while providing clean console output.

This module provides a Logger class that:
- Captures ALL logs (DEBUG level) to a file for debugging
- Provides color-coded console output for key messages
- Strips ANSI codes from file output for clean logs
"""

import logging
import re
from pathlib import Path
from typing import Optional


class Logger:
    """
    A logger that captures all debug output to a file while providing clean console messages.

    Usage:
        logger = Logger(enable_colors=True)
        logger.setup_file_logging(Path("test.log"))
        logger.print_step("Starting task")
        logger.print_success("Task completed")
        logger.close()

    Or as a context manager:
        with Logger(enable_colors=True) as logger:
            logger.setup_file_logging(Path("test.log"))
            logger.print_step("Starting task")
    """

    # Color codes
    GREEN = "\033[92m"
    RED = "\033[91m"
    YELLOW = "\033[93m"
    BLUE = "\033[94m"
    RESET = "\033[0m"

    def __init__(self, enable_colors: bool = True):
        """
        Initialize the logger.

        Args:
            enable_colors: Whether to use color codes in console output
        """
        self.log_file = None
        self.file_handler = None
        self.enable_colors = enable_colors
        self._original_root_level = None

        # Set up color codes based on preference
        if not enable_colors:
            self.GREEN = self.RED = self.YELLOW = self.BLUE = self.RESET = ""

    def setup_file_logging(
        self,
        log_file_path: Path | str,
        capture_loggers: Optional[list[str]] = None
    ):
        """
        Set up file logging to capture all logs at DEBUG level.

        This sets up a file handler that captures ALL logs from the application
        and third-party libraries at DEBUG level, while keeping console output clean.

        Args:
            log_file_path: Path to the log file
            capture_loggers: List of specific logger names to capture at DEBUG level.
                           If None, uses a default list of common loggers.
        """
        log_file_path = Path(log_file_path)

        # Open log file
        self.log_file = log_file_path.open("w", encoding="utf-8")

        # Set up file handler to capture ALL logs at DEBUG level
        self.file_handler = logging.FileHandler(log_file_path, mode="a", encoding="utf-8")
        self.file_handler.setLevel(logging.DEBUG)
        file_formatter = logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            datefmt="%H:%M:%S"
        )
        self.file_handler.setFormatter(file_formatter)

        # Add file handler to root logger to capture everything
        root_logger = logging.getLogger()
        self._original_root_level = root_logger.level
        root_logger.setLevel(logging.DEBUG)
        root_logger.addHandler(self.file_handler)

        # Set DEBUG level on specific loggers we care about
        if capture_loggers is None:
            capture_loggers = [
                "src.core",
                "src.core_utils",
                "src.verify",
                "src.sample",
                "openai",
                "httpcore",
                "urllib3.connectionpool",
            ]

        for logger_name in capture_loggers:
            logger = logging.getLogger(logger_name)
            logger.setLevel(logging.DEBUG)

    def log_to_file(self, msg: str, prefix: str = ""):
        """
        Write message to log file, stripping ANSI color codes.

        Args:
            msg: Message to log
            prefix: Optional prefix to add before the message
        """
        if self.log_file:
            # Strip ANSI color codes for log file
            clean_msg = re.sub(r"\033\[[0-9;]+m", "", msg)
            self.log_file.write(f"{prefix}{clean_msg}\n")
            self.log_file.flush()

    def print_step(self, msg: str):
        """Print a step message (blue, with >>> prefix)."""
        colored_msg = f"\n{self.BLUE}>>> {msg}{self.RESET}"
        print(colored_msg)
        self.log_to_file(msg, "\n>>> ")

    def print_success(self, msg: str):
        """Print a success message (green, with ✓ prefix)."""
        colored_msg = f"{self.GREEN}✓ {msg}{self.RESET}"
        print(colored_msg)
        self.log_to_file(msg, "✓ ")

    def print_error(self, msg: str):
        """Print an error message (red, with ✗ prefix)."""
        colored_msg = f"{self.RED}✗ {msg}{self.RESET}"
        print(colored_msg)
        self.log_to_file(msg, "✗ ")

    def print_info(self, msg: str):
        """Print an info message (yellow, with indent)."""
        colored_msg = f"{self.YELLOW}  {msg}{self.RESET}"
        print(colored_msg)
        self.log_to_file(msg, "  ")

    def print(self, msg: str):
        """Plain print that also logs to file (no colors, no prefix)."""
        print(msg)
        self.log_to_file(msg)

    def close(self):
        """Close the log file and clean up handlers."""
        if self.file_handler:
            # Remove handler from root logger
            root_logger = logging.getLogger()
            root_logger.removeHandler(self.file_handler)

            # Restore original log level
            if self._original_root_level is not None:
                root_logger.setLevel(self._original_root_level)

            # Close the handler
            self.file_handler.close()
            self.file_handler = None

        if self.log_file:
            self.log_file.close()
            self.log_file = None

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit - clean up resources."""
        self.close()
        return False  # Don't suppress exceptions
