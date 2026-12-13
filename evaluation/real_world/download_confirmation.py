"""
Download the confirmation datasets (confirmation_expectations.py).

    python -m evaluation.real_world.download_confirmation

Each download is checked against the SHA-256, row count and columns recorded
in evaluation/distributions_preregistration.md before it is saved.
"""

from evaluation.real_world.download_datasets import DATASET_DIR
from evaluation.real_world.download_holdout import HoldoutFile, download_holdout_file

RDATASETS_CSV = (
    "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/"
)

CONFIRMATION_FILES = (
    HoldoutFile(
        filename="cars93.csv",
        url=RDATASETS_CSV + "MASS/Cars93.csv",
        sha256="76e8954021cf7587dfaee9b1903424a820e07d84bfed94b18eb163b4cc64fa76",
        rows=93,
        columns=(
            "rownames",
            "Manufacturer",
            "Model",
            "Type",
            "Min.Price",
            "Price",
            "Max.Price",
            "MPG.city",
            "MPG.highway",
            "AirBags",
            "DriveTrain",
            "Cylinders",
            "EngineSize",
            "Horsepower",
            "RPM",
            "Rev.per.mile",
            "Man.trans.avail",
            "Fuel.tank.capacity",
            "Passengers",
            "Length",
            "Wheelbase",
            "Width",
            "Turn.circle",
            "Rear.seat.room",
            "Luggage.room",
            "Weight",
            "Origin",
            "Make",
        ),
    ),
    HoldoutFile(
        filename="economics.csv",
        url=RDATASETS_CSV + "ggplot2/economics.csv",
        sha256="4d31c9d81990272ab66ecf263d510c8ff51a744cba958c31ad823e3328a464fb",
        rows=574,
        columns=("rownames", "date", "pce", "pop", "psavert", "uempmed", "unemploy"),
    ),
    HoldoutFile(
        filename="trees.csv",
        url=RDATASETS_CSV + "datasets/trees.csv",
        sha256="7547a8a919872cf39d2e77db7a2945e1abe258e0c40e3f2482586103fa2f7948",
        rows=31,
        columns=("rownames", "Girth", "Height", "Volume"),
    ),
    HoldoutFile(
        filename="nyc_weather.csv",
        url=RDATASETS_CSV + "nycflights13/weather.csv",
        sha256="e69580cc3c18070692b6bf2f52e890803a313507c23283b15f06dbbae86451cf",
        rows=26115,
        columns=(
            "rownames",
            "origin",
            "year",
            "month",
            "day",
            "hour",
            "temp",
            "dewp",
            "humid",
            "wind_dir",
            "wind_speed",
            "wind_gust",
            "precip",
            "pressure",
            "visib",
            "time_hour",
        ),
    ),
)


def main() -> None:
    DATASET_DIR.mkdir(parents=True, exist_ok=True)

    for spec in CONFIRMATION_FILES:
        frame = download_holdout_file(spec)
        print(
            f"Saved {DATASET_DIR / spec.filename}: {len(frame)} rows, checksum verified"
        )


if __name__ == "__main__":
    main()
