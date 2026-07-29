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


class TrackLogParser:
    """Parses key=value style track/sensor logs into a pandas DataFrame.

    Usage:
        parser = TrackLogParser()
        df = parser.parse_file("data/raw/track_parameter_logs_50000.txt")
    """

    # Structural pattern: a bracketed timestamp, then a message-type token,
    # then a free-form tail of key=value pairs. This regex describes the
    # *shape* of a log line, not any particular field within it.
    LINE_PATTERN = re.compile(
        r"^\[(?P<timestamp>[^\]]+)\]\s+(?P<msg_type>\S+)\s+(?P<rest>.*)$"
    )

    # Generic key=value extractor. Matches ANY alphanumeric key followed by
    # '=' and a non-whitespace value - it does not know or care what keys
    # exist, so it works unchanged if the log format grows new fields
    # (e.g. a future "Bearing=..." or "ThreatLevel=..." field just shows up
    # as a new column automatically).
    KV_PATTERN = re.compile(r"(?P<key>\w+)=(?P<value>\S+)")

    def __init__(
        self,
        timestamp_col: str = "Timestamp",
        msg_type_col: str = "MsgType",
        strict: bool = False,
        encoding: str = "utf-8",
    ) -> None:
        """
        Args:
            timestamp_col: column name to store the parsed timestamp under.
            msg_type_col: column name to store the parsed message type under.
            strict: if True, raise LogParseError on the first malformed
                line. If False (default), log a warning, record the line
                number, and continue parsing the rest of the file.
            encoding: text encoding used to open the log file.
        """
        self.timestamp_col = timestamp_col
        self.msg_type_col = msg_type_col
        self.strict = strict
        self.encoding = encoding
        self._malformed_lines: List[int] = []

    def parse_line(self, line: str) -> Optional[Dict[str, str]]:
        """Parse a single raw log line into a flat dict of column -> value.

        Values are returned as raw strings; type conversion (to float,
        int, datetime, etc.) is intentionally left to the cleaning module,
        since deciding *how* to convert each field is a cleaning decision,
        not a parsing one.

        Returns:
            A dict of {column_name: raw_string_value}, or None if the line
            is blank or does not match the expected structural pattern.
        """
        line = line.strip()
        if not line:
            return None

        match = self.LINE_PATTERN.match(line)
        if not match:
            return None

        record: Dict[str, str] = {
            self.timestamp_col: match.group("timestamp"),
            self.msg_type_col: match.group("msg_type"),
        }

        for kv_match in self.KV_PATTERN.finditer(match.group("rest")):
            record[kv_match.group("key")] = kv_match.group("value")

        return record

    def parse_file(self, filepath: Union[str, Path]) -> pd.DataFrame:
        """Parse an entire log file into a pandas DataFrame.

        Every distinct key seen anywhere in the file becomes a column in
        the returned DataFrame. If a particular line didn't include some
        key that other lines had, that cell is left as NaN - this is
        expected, and is handled by the cleaning module downstream, not here.

        Args:
            filepath: path to the raw log file.

        Returns:
            A pandas DataFrame with one row per successfully parsed line.

        Raises:
            FileNotFoundError: if filepath does not exist.
            LogParseError: if strict=True and a line fails to parse.
        """
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"Log file not found: {filepath}")

        records: List[Dict[str, str]] = []
        self._malformed_lines = []

        with open(filepath, "r", encoding=self.encoding) as f:
            for line_no, raw_line in enumerate(f, start=1):
                parsed = self.parse_line(raw_line)
                if parsed is None:
                    if raw_line.strip():  # genuinely blank lines are not errors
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