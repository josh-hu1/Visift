"""
Download the held-out real-world datasets (holdout_expectations.py).

    python -m evaluation.real_world.download_holdout

Each file is used exactly as distributed, so each download is checked
against the SHA-256 recorded in holdout_preregistration.md before it is
saved: a changed upstream file stops the run instead of silently changing
the benchmark.
"""

import hashlib
from dataclasses import dataclass
from io import BytesIO

import pandas as pd

from evaluation.real_world.download_datasets import DATASET_DIR, download_bytes


@dataclass(frozen=True)
class HoldoutFile:
    filename: str
    url: str
    sha256: str
    rows: int
    columns: tuple[str, ...]


SEABORN_DATA = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/"

HOLDOUT_FILES = (
    HoldoutFile(
        filename="tips.csv",
        url=SEABORN_DATA + "tips.csv",
        sha256="e54cc4d2ce1bff65d32ca60b3e4b802e06bde1d7e7caf6f796f6bf7370e863b0",
        rows=244,
        columns=("total_bill", "tip", "sex", "smoker", "day", "time", "size"),
    ),
    HoldoutFile(
        filename="diamonds.csv",
        url=SEABORN_DATA + "diamonds.csv",
        sha256="9574730b03aba241d899c4a97511c5061b19358fab89510774fb6c24168345c4",
        rows=53940,
        columns=(
            "carat",
            "cut",
            "color",
            "clarity",
            "depth",
            "table",
            "price",
            "x",
            "y",
            "z",
        ),
    ),
    HoldoutFile(
        filename="auto_mpg.csv",
        url=SEABORN_DATA + "mpg.csv",
        sha256="c14b8b855ea7ee86cb9736bf8caaf281c4685ca08826f3eb2acaccaaf40f0d5a",
        rows=398,
        columns=(
            "mpg",
            "cylinders",
            "displacement",
            "horsepower",
            "weight",
            "acceleration",
            "model_year",
            "origin",
            "name",
        ),
    ),
    HoldoutFile(
        filename="pima_diabetes.csv",
        url="https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv",
        sha256="698c203a14aa31941d2251175330c9199f3ccdb31597abbba2a3e35416257a72",
        rows=768,
        columns=(
            "Pregnancies",
            "Glucose",
            "BloodPressure",
            "SkinThickness",
            "Insulin",
            "BMI",
            "DiabetesPedigreeFunction",
            "Age",
            "Outcome",
        ),
    ),
)


def download_holdout_file(spec: HoldoutFile) -> pd.DataFrame:
    """
    Download one file, check its checksum, shape and columns, then save it.
    """

    content = download_bytes(spec.url)
    digest = hashlib.sha256(content).hexdigest()

    if digest != spec.sha256:
        raise ValueError(
            f"{spec.filename}: SHA-256 {digest} does not match the "
            f"pre-registered {spec.sha256}. The upstream file changed; "
            "do not update the checksum without a new pre-registration."
        )

    frame = pd.read_csv(BytesIO(content))

    if tuple(frame.columns) != spec.columns or len(frame) != spec.rows:
        raise ValueError(
            f"{spec.filename}: expected {spec.rows} rows and columns "
            f"{spec.columns}, got {len(frame)} rows and {tuple(frame.columns)}"
        )

    (DATASET_DIR / spec.filename).write_bytes(content)

    return frame


def main() -> None:
    DATASET_DIR.mkdir(parents=True, exist_ok=True)

    print()
    print("VISIFT HELD-OUT DATASET DOWNLOAD")
    print("=" * 64)

    for spec in HOLDOUT_FILES:
        frame = download_holdout_file(spec)
        print(
            f"Saved {DATASET_DIR / spec.filename}: {len(frame)} rows, "
            f"{len(frame.columns)} columns, checksum verified"
        )

    print()


if __name__ == "__main__":
    main()
