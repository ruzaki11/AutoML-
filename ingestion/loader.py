
# SUPPORTED FORMATS:
#   .csv              — comma-separated values
#   .tsv / .txt       — tab-separated values
#   .xlsx / .xls      — Excel workbooks (openpyxl)
#   .json / .jsonl    — JSON and newline-delimited JSON
#   .parquet          — Apache Parquet (pyarrow)
#   .sqlite / .db     — SQLite databases
#   .html / .htm      — HTML tables

import os
import io
import json
import sqlite3
import tempfile
import pandas as pd
from pathlib import Path

from utils.logger import get_logger



logger = get_logger(__name__)

EXTENSION_MAP = {
    ".csv":     "_load_csv",
    ".tsv":     "_load_tsv",
    ".txt":     "_load_tsv",
    ".xlsx":    "_load_excel",
    ".xls":     "_load_excel",
    ".json":    "_load_json",
    ".jsonl":   "_load_jsonl",
    ".parquet": "_load_parquet",
    ".sqlite":  "_load_sqlite",
    ".db":      "_load_sqlite",
    ".html":    "_load_html",
    ".htm":     "_load_html",
}


class DataLoader:
    """
    Detects file format by extension, loads into a DataFrame,
    then validates and cleans.

    Two ways to use:
      1. DataLoader("path/to/file.csv").load()
      2. DataLoader(file_bytes=raw_bytes, filename="data.xlsx").load()
         (for web API uploads where you have bytes in memory)
    """

    def __init__(self, filepath: str = None, file_bytes: bytes = None, filename: str = None):
        if filepath is None and file_bytes is None:
            raise ValueError("Provide either filepath or file_bytes + filename.")

        self.filepath   = filepath
        self.file_bytes = file_bytes
        self.filename   = filename or (os.path.basename(filepath) if filepath else "upload")
        self.extension  = Path(self.filename).suffix.lower()

        self.df           = None
        self.issues       = []
        self.original_shape = None
        self.file_format  = None


    def load(self) -> pd.DataFrame:
        self._dispatch()
        self._validate()
        self._basic_clean()
        self._report()
        return self.df



    def _dispatch(self):
        handler_name = EXTENSION_MAP.get(self.extension)
        if handler_name is None:
            supported = ", ".join(sorted(EXTENSION_MAP.keys()))
            raise ValueError(
                f"Unsupported format: '{self.extension}'. Supported: {supported}"
            )
        logger.info(f"Loading '{self.filename}' [{self.extension.upper()}]...")
        self.file_format = self.extension.lstrip(".")
        getattr(self, handler_name)()
        self.original_shape = self.df.shape
        logger.info(f"Raw shape: {self.original_shape[0]} rows x {self.original_shape[1]} cols")

    # ── Format handlers ───────────────────────────────────────────────

    def _load_csv(self):
        source = self._get_source()

        for enc in ("utf-8", "utf-8-sig", "latin-1", "cp1252"):
            try:
                df = pd.read_csv(source, encoding=enc, engine="python")

            # 🔥 Detect bad header
                numeric_like = 0
                for col in df.columns:
                    try:
                        float(col)
                        numeric_like += 1
                    except:
                        pass

                if numeric_like >= len(df.columns) / 2:
                    logger.warning("Detected missing header — fixing...")

                    if hasattr(source, "seek"):
                        source.seek(0)

                    df = pd.read_csv(source, encoding=enc, header=None)

                    df.columns = [
                        f"feature_{i}" for i in range(df.shape[1] - 1)
                ] + ["target"]

                self.df = df
                return

            except UnicodeDecodeError:
                if hasattr(source, "seek"):
                    source.seek(0)

        raise ValueError("Could not decode CSV")
    def _load_tsv(self):
        """Tab-separated values (.tsv, .txt)."""
        source = self._get_source()
        for enc in ("utf-8", "utf-8-sig", "latin-1", "cp1252"):
            try:
                self.df = pd.read_csv(source, sep="\t", encoding=enc)
                return
            except UnicodeDecodeError:
                if hasattr(source, "seek"):
                    source.seek(0)

    def _load_excel(self):
        """
        Excel .xlsx / .xls — loads the first non-empty sheet.
        Warns if multiple sheets exist.
        """
        source = self._get_source()
        xl = pd.ExcelFile(source, engine="openpyxl")
        sheets = xl.sheet_names
        if len(sheets) > 1:
            logger.warning(
                f"Excel workbook has {len(sheets)} sheets: {sheets}. "
                f"Loading sheet '{sheets[0]}'. Reorder sheets to load a different one."
            )
        for sheet in sheets:
            df = xl.parse(sheet)
            if not df.empty:
                self.df = df
                logger.info(f"Sheet loaded: '{sheet}'")
                return
        raise ValueError("All sheets in the Excel file are empty.")

    def _load_json(self):
        """
        JSON files. Handles:
          - Array of objects:  [{...}, {...}]    <- most common
          - Dict of columns:   {"col": [...]}    <- columnar
          - Nested dict:       {"data": [{...}]} <- API responses
        """
        source = self._get_source()
        if isinstance(source, str):
            with open(source, "r", encoding="utf-8") as f:
                raw = json.load(f)
        else:
            raw = json.load(source)

        if isinstance(raw, list):
            self.df = pd.DataFrame(raw)
        elif isinstance(raw, dict):
            list_keys = [k for k, v in raw.items() if isinstance(v, list)]
            if len(list_keys) == 1:
                logger.info(f"JSON: using key '{list_keys[0]}' as records.")
                self.df = pd.DataFrame(raw[list_keys[0]])
            elif len(list_keys) > 1:
                best = max(list_keys, key=lambda k: len(raw[k]))
                logger.warning(f"Multiple list keys {list_keys} — using '{best}' (longest).")
                self.df = pd.DataFrame(raw[best])
            else:
                self.df = pd.DataFrame(raw)   # columnar dict
        else:
            raise ValueError("JSON must be an array or object at the top level.")

        # Flatten one level of nested dicts (common in API responses)
        self.df = pd.json_normalize(self.df.to_dict(orient="records"))

    def _load_jsonl(self):
        """
        Newline-delimited JSON (.jsonl) — one JSON object per line.
        Used in ML datasets, logs, and Hugging Face exports.
        """
        source = self._get_source()
        if isinstance(source, str):
            lines = open(source, "r", encoding="utf-8").readlines()
        else:
            lines = source.read().decode("utf-8").splitlines()

        records = []
        for i, line in enumerate(lines):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                logger.warning(f"Skipping malformed JSONL line {i+1}: {e}")

        if not records:
            raise ValueError("No valid JSON lines found.")
        self.df = pd.DataFrame(records)

    def _load_parquet(self):
        """
        Apache Parquet — efficient columnar format for large datasets.
        Requires pyarrow: pip install pyarrow
        """
        source = self._get_source()
        try:
            self.df = pd.read_parquet(source)
        except ImportError:
            raise ImportError(
                "Parquet support requires pyarrow. Install: pip install pyarrow"
            )

    def _load_sqlite(self):
        """
        SQLite .db / .sqlite files.
        Picks the table with the most rows when multiple tables exist.
        Supports both file paths and in-memory bytes.
        """
        if self.file_bytes:
            tmp = tempfile.NamedTemporaryFile(suffix=".sqlite", delete=False)
            tmp.write(self.file_bytes)
            tmp.flush()
            db_path = tmp.name
            cleanup = True
        else:
            db_path = self.filepath
            cleanup = False

        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
        tables = [row[0] for row in cursor.fetchall()]

        if not tables:
            raise ValueError("SQLite database contains no tables.")

        if len(tables) > 1:
            sizes = {}
            for t in tables:
                cursor.execute(f"SELECT COUNT(*) FROM '{t}'")
                sizes[t] = cursor.fetchone()[0]
            chosen = max(sizes, key=sizes.get)
            logger.warning(
                f"Database has {len(tables)} tables: {tables}. "
                f"Loading '{chosen}' ({sizes[chosen]} rows — largest)."
            )
        else:
            chosen = tables[0]

        self.df = pd.read_sql_query(f"SELECT * FROM '{chosen}'", conn)
        conn.close()
        if cleanup:
            os.unlink(db_path)

    def _load_html(self):
        """
        HTML files — extracts the largest <table> element.
        Useful for data copied from web pages or reports.
        """
        source = self._get_source()
        tables = pd.read_html(source)
        if not tables:
            raise ValueError("No <table> elements found in the HTML file.")
        if len(tables) > 1:
            logger.warning(f"Found {len(tables)} HTML tables — loading the largest.")
        self.df = max(tables, key=len)

    # ── Source helper ─────────────────────────────────────────────────

    def _get_source(self):
        """Returns filepath string or BytesIO depending on how we were constructed."""
        if self.file_bytes is not None:
            return io.BytesIO(self.file_bytes)
        return self.filepath

    # ── Validation ────────────────────────────────────────────────────

    def _validate(self):
        if self.df is None or self.df.empty:
            raise ValueError("File loaded but produced an empty DataFrame.")

        if len(self.df) < 10:
            self.issues.append(f"Only {len(self.df)} rows — model may be unreliable.")

        n_dup = self.df.duplicated().sum()
        if n_dup > 0:
            self.issues.append(f"{n_dup} duplicate rows will be dropped.")

        fully_null = [c for c in self.df.columns if self.df[c].isnull().all()]
        if fully_null:
            self.issues.append(f"Fully-empty columns (will be dropped): {fully_null}")

    # ── Cleaning ──────────────────────────────────────────────────────

    def _basic_clean(self):
        # Drop fully-null columns
        fully_null = [c for c in self.df.columns if self.df[c].isnull().all()]
        self.df.drop(columns=fully_null, inplace=True)

        # Drop duplicate rows
        self.df.drop_duplicates(inplace=True)
        self.df.reset_index(drop=True, inplace=True)

        # Clean column names
        self.df.columns = [str(c).strip() for c in self.df.columns]

        # Strip whitespace from string cells
        str_cols = self.df.select_dtypes(include=["object"]).columns
        for col in str_cols:
            self.df[col] = self.df[col].str.strip()

    # ── Report ────────────────────────────────────────────────────────

    def _report(self):
        logger.info("─" * 55)
        logger.info(f"Format  : {self.file_format.upper()}")
        logger.info(f"Shape   : {self.df.shape[0]} rows x {self.df.shape[1]} columns")
        for col in self.df.columns:
            null_pct = self.df[col].isnull().mean() * 100
            logger.info(
                f"  {col:30s}  dtype={str(self.df[col].dtype):10s}  nulls={null_pct:.1f}%"
            )
        for issue in self.issues:
            logger.warning(f"ISSUE: {issue}")
        logger.info("─" * 55)
