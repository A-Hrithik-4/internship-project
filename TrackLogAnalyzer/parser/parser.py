"""
parser/parser.py

Generic, schema-agnostic parser for TRACK_DATA-style sensor/radar logs.

Log line format expected:
    [TIMESTAMP] MESSAGE_TYPE key1=value1 key2=value2 ...

Example:
    [2026-07-01 10:00:00.953] TRACK_DATA TrackID=1001 Range=59809.59 Azimuth=9.000 ...

Design goals (see project requirements):
    1. No hardcoded field names for log CONTENT - only the structural parts
       of the line (timestamp, message type) are fixed, since those come
       from the log's syntax, not from what a track happens to report.
    2. New key=value fields in future log versions are picked up
       automatically as new DataFrame columns, with no code changes.
    3. This module is self-contained and independent: it has no
       dependency on any other project module (cleaner, statistics, etc.),
       so it can be reused standalone or swapped out.
    4. Malformed lines are logged and skipped by default (never silently
       dropped without a trace, never a hard crash) - a `strict` mode is
       available for callers who want parsing to fail loudly instead.
"""

import re
import logging
from pathlib import Path
from typing import Dict, List, Optional, Union

import pandas as pd

logger = logging.getLogger(__name__)


class LogParseError(Exception):
    """Raised when a log line cannot be parsed and strict mode is enabled."""


DEFAULT_COLUMNS = [
    "Timestamp", "MsgType", "TrackID", "Range", "Azimuth", "Elevation",
    "Velocity", "Heading", "Latitude", "Longitude", "Quality",
    "TrackStatus", "SNR", "UpdateRate"
]


class TrackLogParser:
    """Parses key=value style or comma-separated track/sensor logs into a pandas DataFrame.

    Usage:
        parser = TrackLogParser()
        df = parser.parse_file("data/raw/track_parameter_logs_50000.txt")
    """

    # Structural pattern: a bracketed timestamp, then a message-type token,
    # then a free-form tail of key=value pairs.
    LINE_PATTERN = re.compile(
        r"^\[(?P<timestamp>[^\]]+)\]\s+(?P<msg_type>\S+)\s+(?P<rest>.*)$"
    )

    # Generic key=value extractor.
    KV_PATTERN = re.compile(r"(?P<key>\w+)=(?P<value>\S+)")

    def __init__(
        self,
        timestamp_col: str = "Timestamp",
        msg_type_col: str = "MsgType",
        strict: bool = False,
        encoding: str = "utf-8",
    ) -> None:
        self.timestamp_col = timestamp_col
        self.msg_type_col = msg_type_col
        self.strict = strict
        self.encoding = encoding
        self._malformed_lines: List[int] = []

    def parse_line(self, line: str) -> Optional[Dict[str, str]]:
        """Parse a single raw log line (Key=Value or CSV format) into a flat dict.

        Returns:
            A dict of {column_name: raw_string_value}, or None if blank/unparseable.
        """
        line = line.strip()
        if not line:
            return None

        # 1. Try Key=Value pattern: [2026-07-01 ...] TRACK_DATA Key=Value ...
        match = self.LINE_PATTERN.match(line)
        if match:
            record: Dict[str, str] = {
                self.timestamp_col: match.group("timestamp"),
                self.msg_type_col: match.group("msg_type"),
            }
            for kv_match in self.KV_PATTERN.finditer(match.group("rest")):
                record[kv_match.group("key")] = kv_match.group("value")
            return record

        # 2. Try Comma-Separated (CSV) format
        if "," in line:
            parts = [p.strip() for p in line.split(",")]
            if parts[0].lower() == "timestamp":
                return None  # Header row
            if len(parts) == len(DEFAULT_COLUMNS):
                return dict(zip(DEFAULT_COLUMNS, parts))
            if len(parts) >= 2:
                cols = DEFAULT_COLUMNS[:len(parts)]
                return dict(zip(cols, parts))

        return None

    def parse_file(self, filepath: Union[str, Path]) -> pd.DataFrame:
        """Parse an entire log file into a pandas DataFrame. Supports both
        Key=Value textual logs and comma-separated CSV logs (with or without header).
        """
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"Log file not found: {filepath}")

        self._malformed_lines = []

        # Handle PDF files
        if filepath.suffix.lower() == ".pdf":
            return self._parse_pdf_file(filepath)

        # Peek at the first non-empty line to detect format
        first_line = ""
        with open(filepath, "r", encoding=self.encoding, errors="replace") as f:
            for raw_line in f:
                if raw_line.strip():
                    first_line = raw_line.strip()
                    break

        # If file is comma-delimited CSV format
        if "," in first_line:
            try:
                parts = [p.strip() for p in first_line.split(",")]
                has_header = any(
                    p.lower() in ("timestamp", "trackid", "msgtype", "range") for p in parts
                )
                if has_header:
                    df = pd.read_csv(filepath, encoding=self.encoding)
                elif len(parts) == len(DEFAULT_COLUMNS):
                    df = pd.read_csv(filepath, names=DEFAULT_COLUMNS, encoding=self.encoding)
                else:
                    df = pd.read_csv(filepath, encoding=self.encoding)

                df.columns = [str(c).strip() for c in df.columns]
                logger.info(f"Parsed {len(df)} record(s) with {len(df.columns)} column(s) from CSV '{filepath.name}'.")
                return df
            except Exception as exc:
                logger.warning(f"CSV fast-path failed, falling back to line parser: {exc}")

    def _parse_pdf_file(self, filepath: Path) -> pd.DataFrame:
        """Extract text content from a PDF file and parse log records."""
        lines: List[str] = []
        try:
            with open(filepath, "rb") as f:
                raw_bytes = f.read()
                text_content = raw_bytes.decode("latin1", errors="ignore")
                # Extract text within parentheses (standard PDF string objects)
                pdf_strings = re.findall(r"\(([^)]+)\)", text_content)
                if pdf_strings:
                    lines = "\n".join(pdf_strings).splitlines()
                else:
                    lines = text_content.splitlines()
        except Exception as exc:
            logger.warning(f"PDF extraction error: {exc}")

        records: List[Dict[str, str]] = []
        for line in lines:
            parsed = self.parse_line(line)
            if parsed is not None:
                records.append(parsed)

        df = pd.DataFrame(records)
        logger.info(f"Parsed {len(df)} record(s) from PDF file '{filepath.name}'.")
        return df

        # Line-by-line parsing fallback
        records: List[Dict[str, str]] = []
        with open(filepath, "r", encoding=self.encoding, errors="replace") as f:
            for line_no, raw_line in enumerate(f, start=1):
                parsed = self.parse_line(raw_line)
                if parsed is None:
                    if raw_line.strip() and not raw_line.strip().lower().startswith("timestamp,"):
                        self._malformed_lines.append(line_no)
                        msg = (
                            f"Could not parse line {line_no}: "
                            f"{raw_line.strip()[:120]!r}"
                        )
                        if self.strict:
                            raise LogParseError(msg)
                        logger.warning(msg)
                    continue
                records.append(parsed)

        if not records:
            logger.warning(f"No valid records parsed from {filepath}")

        df = pd.DataFrame(records)
        logger.info(
            f"Parsed {len(df)} record(s) with {len(df.columns)} column(s) "
            f"from '{filepath.name}' "
            f"({len(self._malformed_lines)} line(s) skipped)."
        )
        return df

    @property
    def malformed_line_numbers(self) -> List[int]:
        """1-indexed line numbers that failed to parse during the most
        recent parse_file() call. Empty list if none failed."""
        return list(self._malformed_lines)


if __name__ == "__main__":
    # Simple manual/CLI check: `python parser.py <path_to_log_file>`
    import sys

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )

    if len(sys.argv) < 2:
        print("Usage: python parser.py <path_to_log_file>")
        sys.exit(1)

    log_parser = TrackLogParser()
    result_df = log_parser.parse_file(sys.argv[1])

    print(result_df.head())
    print(f"\nShape: {result_df.shape}")
    print(f"Columns: {list(result_df.columns)}")
    if log_parser.malformed_line_numbers:
        print(
            f"Skipped {len(log_parser.malformed_line_numbers)} malformed "
            f"line(s): {log_parser.malformed_line_numbers[:10]}"
            f"{' ...' if len(log_parser.malformed_line_numbers) > 10 else ''}"
        )