"""
load and merge ieee data (which is in 2 csvs: transaction and identity features)
this is a py instead of ipynb cuz no reason to fragment

left join identity feature csv onto transaction feature csv with id as TransactionID

save path option below control if/where the merged csv is saved
saving is off by default since its just going to be called by ieee.ipynb and saved in memory

this py doesnt do any of the missing value processing
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IEEE_DATA_DIR = PROJECT_ROOT / "data" / "ieee"

TRANSACTION_FILENAME = "train_transaction.csv"
IDENTITY_FILENAME = "train_identity.csv"
JOIN_KEY = "TransactionID"
TARGET = "isFraud"

SAVE_MERGED_DATA = False
MERGED_SAVE_PATH = DEFAULT_IEEE_DATA_DIR / "train_merged.csv"


@dataclass(frozen=True)
class IEEEMergeReport:
    transaction_rows: int
    identity_rows_loaded: int
    merged_rows: int
    transactions_with_identity: int
    transactions_without_identity: int

    @property
    def identity_coverage(self) -> float:
        if self.transaction_rows == 0:
            return 0.0
        return self.transactions_with_identity / self.transaction_rows

    def as_dict(self) -> dict[str, int | float]:
        return {
            "transaction rows": self.transaction_rows,
            "identity rows loaded": self.identity_rows_loaded,
            "merged rows": self.merged_rows,
            "transactions with identity": self.transactions_with_identity,
            "transactions without identity": self.transactions_without_identity,
            "identity coverage": self.identity_coverage,
        }


def _require_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(
            f"Required IEEE-CIS file not found: {path}. "
            "See README.md for download instructions."
        )


def _validate_table(
    frame: pd.DataFrame,
    *,
    table_name: str,
    required_columns: set[str],
) -> None:
    missing_columns = sorted(required_columns - set(frame.columns))
    if missing_columns:
        raise ValueError(
            f"{table_name} is missing required columns: {missing_columns}"
        )

    if frame[JOIN_KEY].isna().any():
        raise ValueError(f"{table_name}.{JOIN_KEY} contains missing values.")

    duplicate_count = int(frame[JOIN_KEY].duplicated().sum())
    if duplicate_count:
        raise ValueError(
            f"{table_name}.{JOIN_KEY} must be unique; found "
            f"{duplicate_count:,} duplicate IDs."
        )


def load_ieee_training_tables(
    data_dir: str | Path = DEFAULT_IEEE_DATA_DIR,
    *,
    transaction_rows: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if transaction_rows is not None and transaction_rows <= 0:
        raise ValueError("transaction_rows must be a positive integer or None.")

    data_dir = Path(data_dir)
    transaction_path = data_dir / TRANSACTION_FILENAME
    identity_path = data_dir / IDENTITY_FILENAME
    _require_file(transaction_path)
    _require_file(identity_path)

    transactions = pd.read_csv(
        transaction_path,
        nrows=transaction_rows,
        low_memory=False,
    )
    identity = pd.read_csv(identity_path, low_memory=False)

    _validate_table(
        transactions,
        table_name=TRANSACTION_FILENAME,
        required_columns={JOIN_KEY, TARGET},
    )
    _validate_table(
        identity,
        table_name=IDENTITY_FILENAME,
        required_columns={JOIN_KEY},
    )

    target_values = set(transactions[TARGET].dropna().unique())
    if not target_values.issubset({0, 1}):
        raise ValueError(
            f"{TRANSACTION_FILENAME}.{TARGET} must contain only 0 and 1; "
            f"found {sorted(target_values)}."
        )
    if transactions[TARGET].isna().any():
        raise ValueError(f"{TRANSACTION_FILENAME}.{TARGET} contains missing labels.")

    if transaction_rows is not None:
        identity = identity[identity[JOIN_KEY].isin(transactions[JOIN_KEY])].copy()

    return transactions, identity


def merge_ieee_training_tables(
    transactions: pd.DataFrame,
    identity: pd.DataFrame,
    *,
    add_identity_indicator: bool = False,
) -> tuple[pd.DataFrame, IEEEMergeReport]:
    _validate_table(
        transactions,
        table_name="transactions",
        required_columns={JOIN_KEY, TARGET},
    )
    _validate_table(
        identity,
        table_name="identity",
        required_columns={JOIN_KEY},
    )

    overlapping_features = (set(transactions.columns) & set(identity.columns)) - {
        JOIN_KEY
    }
    if overlapping_features:
        raise ValueError(
            "Transaction and identity tables contain overlapping non-key "
            f"columns: {sorted(overlapping_features)}"
        )

    has_identity = transactions[JOIN_KEY].isin(identity[JOIN_KEY])

    aligned_identity = (
        identity.set_index(JOIN_KEY)
        .reindex(transactions[JOIN_KEY].to_numpy())
        .reset_index(drop=True)
    )
    merge_parts = [
        transactions.reset_index(drop=True),
        aligned_identity,
    ]

    if add_identity_indicator:
        merge_parts.append(
            pd.Series(
                has_identity.to_numpy(),
                name="has_identity",
            )
        )

    merged = pd.concat(merge_parts, axis=1, copy=False)

    if len(merged) != len(transactions):
        raise RuntimeError(
            "The left join changed the number of transaction rows: "
            f"{len(transactions):,} before and {len(merged):,} after."
        )

    report = IEEEMergeReport(
        transaction_rows=len(transactions),
        identity_rows_loaded=len(identity),
        merged_rows=len(merged),
        transactions_with_identity=int(has_identity.sum()),
        transactions_without_identity=int((~has_identity).sum()),
    )

    return merged, report


def load_and_merge_ieee_training_data(
    data_dir: str | Path = DEFAULT_IEEE_DATA_DIR,
    *,
    transaction_rows: int | None = None,
    add_identity_indicator: bool = False,
    save_merged_data: bool = SAVE_MERGED_DATA,
    save_path: str | Path = MERGED_SAVE_PATH,
) -> tuple[pd.DataFrame, IEEEMergeReport]:
    transactions, identity = load_ieee_training_tables(
        data_dir,
        transaction_rows=transaction_rows,
    )
    merged, report = merge_ieee_training_tables(
        transactions,
        identity,
        add_identity_indicator=add_identity_indicator,
    )

    if save_merged_data:
        save_path = Path(save_path)
        if save_path.suffix.lower() != ".csv":
            raise ValueError("save_path must end in .csv")
        if save_path.exists():
            raise FileExistsError(f"Refusing to overwrite existing file: {save_path}")
        save_path.parent.mkdir(parents=True, exist_ok=True)
        merged.to_csv(save_path, index=False)

    return merged, report
