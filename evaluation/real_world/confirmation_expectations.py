"""
Confirmation datasets, added in December 2026 for the distributions-section
change (evaluation/distributions_preregistration.md).

Four public datasets that Visift had never been run on. Their expected
insights were written from each dataset's documentation and well-known
published analyses, with only the header line, row count and checksum of
each file seen, and committed before any run. They are kept apart from the
original and held-out suites, which are development evidence for this
change. Nothing here may be added, removed or reworded because of how
Visift ranked it.

All four files come from the Rdatasets collection, which adds a ``rownames``
column; files are used exactly as distributed.
"""

from evaluation.real_world.expectations import ExpectedInsight, RealWorldDataset

RDATASETS = "https://github.com/vincentarelbundock/Rdatasets"

CARS93 = RealWorldDataset(
    name="cars93",
    filename="cars93.csv",
    domain="automotive",
    source=f"{RDATASETS} (csv/MASS/Cars93.csv)",
    license_name="Distributed with the R package MASS (GPL-2 | GPL-3)",
    citation=(
        "Lock, R. H. (1993). 1993 New Car Data. Journal of Statistics "
        "Education 1(1). Venables, W. N. and Ripley, B. D. (2002). Modern "
        "Applied Statistics with S, 4th ed. Springer."
    ),
    description="93 new car models sold in the US in 1993: price, fuel economy, engine and size.",
    target="Price",
    target_source="Lock (1993) presents the data for modelling price.",
    expected_insights=(
        ExpectedInsight(
            name="price_vs_horsepower",
            variables=("Horsepower", "Price"),
            acceptable_charts=("scatter",),
            rationale="More powerful cars cost more; Lock's (1993) suggested regression.",
        ),
        ExpectedInsight(
            name="mpg_city_vs_weight",
            variables=("Weight", "MPG.city"),
            acceptable_charts=("scatter",),
            rationale="Heavier cars use more fuel: a strong negative, curved relationship.",
        ),
        ExpectedInsight(
            name="mpg_city_vs_horsepower",
            variables=("Horsepower", "MPG.city"),
            acceptable_charts=("scatter",),
            rationale="More powerful cars get fewer miles per gallon.",
        ),
        ExpectedInsight(
            name="price_by_type",
            variables=("Type", "Price"),
            acceptable_charts=("box", "bar"),
            required_x="Type",
            required_y="Price",
            rationale="Price differs by car type (small cars cheapest, midsize most spread).",
        ),
        ExpectedInsight(
            name="mpg_city_by_type",
            variables=("Type", "MPG.city"),
            acceptable_charts=("box", "bar"),
            required_x="Type",
            required_y="MPG.city",
            rationale="Small cars get far better city mileage than vans and large cars.",
        ),
        ExpectedInsight(
            name="price_distribution",
            variables=("Price",),
            acceptable_charts=("histogram",),
            required_x="Price",
            rationale="Prices are right-skewed with a few expensive models; the usual first look.",
        ),
    ),
    expected_semantics=(),
    preprocessing_notes="Used exactly as distributed.",
)

ECONOMICS = RealWorldDataset(
    name="us_economics",
    filename="economics.csv",
    domain="macroeconomics",
    source=f"{RDATASETS} (csv/ggplot2/economics.csv)",
    license_name="Distributed with the R package ggplot2 (MIT); data from FRED",
    citation=(
        "Wickham, H. (2016). ggplot2: Elegant Graphics for Data Analysis. "
        "Springer. Data from the Federal Reserve Bank of St. Louis (FRED)."
    ),
    description="Monthly US economic series, 1967 to 2015.",
    target="unemploy",
    target_source="Unemployment is the series the ggplot2 book plots first.",
    expected_insights=(
        ExpectedInsight(
            name="unemployment_over_time",
            variables=("date", "unemploy"),
            acceptable_charts=("line",),
            rationale="Unemployment rises in each recession; the ggplot2 book's first time series.",
        ),
        ExpectedInsight(
            name="savings_rate_over_time",
            variables=("date", "psavert"),
            acceptable_charts=("line",),
            rationale="The personal savings rate falls from the 1970s to the mid-2000s.",
        ),
        ExpectedInsight(
            name="unemployment_duration_over_time",
            variables=("date", "uempmed"),
            acceptable_charts=("line",),
            rationale="Median unemployment duration jumps after 2008.",
        ),
        ExpectedInsight(
            name="spending_over_time",
            variables=("date", "pce"),
            acceptable_charts=("line",),
            rationale="Consumer spending grows steadily over the period.",
        ),
    ),
    expected_semantics=(),
    preprocessing_notes="Used exactly as distributed.",
)

TREES = RealWorldDataset(
    name="black_cherry_trees",
    filename="trees.csv",
    domain="forestry",
    source=f"{RDATASETS} (csv/datasets/trees.csv)",
    license_name="Distributed with R's datasets package (GPL-2 | GPL-3)",
    citation=(
        "Ryan, T. A., Joiner, B. L. and Ryan, B. F. (1976). The Minitab "
        "Student Handbook. Duxbury Press. Atkinson, A. C. (1985). Plots, "
        "Transformations and Regression. Oxford."
    ),
    description="Girth, height and timber volume of 31 felled black cherry trees.",
    target="Volume",
    target_source="The data were collected to predict volume from girth and height.",
    expected_insights=(
        ExpectedInsight(
            name="volume_vs_girth",
            variables=("Girth", "Volume"),
            acceptable_charts=("scatter",),
            rationale="Volume rises steeply with girth; the main predictor.",
        ),
        ExpectedInsight(
            name="volume_vs_height",
            variables=("Height", "Volume"),
            acceptable_charts=("scatter",),
            rationale="Taller trees hold more volume, more weakly than girth.",
        ),
    ),
    expected_semantics=(),
    preprocessing_notes="Used exactly as distributed.",
)

NYC_WEATHER = RealWorldDataset(
    name="nyc_weather_2013",
    filename="nyc_weather.csv",
    domain="weather",
    source=f"{RDATASETS} (csv/nycflights13/weather.csv)",
    license_name="Distributed with the R package nycflights13 (CC0)",
    citation=(
        "Wickham, H. (2021). nycflights13: Flights that Departed NYC in 2013. "
        "Wickham, H. and Grolemund, G. (2017). R for Data Science. O'Reilly."
    ),
    description="Hourly weather at the three New York City airports in 2013.",
    target="temp",
    target_source="Temperature is the series the weather data are usually explored by.",
    expected_insights=(
        ExpectedInsight(
            name="temperature_over_time",
            variables=("time_hour", "temp"),
            acceptable_charts=("line",),
            rationale="Temperature follows the seasons across 2013.",
        ),
        ExpectedInsight(
            name="temperature_by_month",
            variables=("month", "temp"),
            acceptable_charts=("box", "bar", "line", "scatter"),
            rationale="The same seasonal cycle, month by month.",
        ),
        ExpectedInsight(
            name="dew_point_vs_temperature",
            variables=("temp", "dewp"),
            acceptable_charts=("scatter",),
            rationale="Dew point tracks temperature closely; it can never exceed it.",
        ),
        ExpectedInsight(
            name="precipitation_distribution",
            variables=("precip",),
            acceptable_charts=("histogram",),
            required_x="precip",
            rationale="Precipitation is zero in almost every hour, with a long tail of rain.",
        ),
    ),
    expected_semantics=(),
    preprocessing_notes="Used exactly as distributed.",
)

CONFIRMATION_DATASETS = (CARS93, ECONOMICS, TREES, NYC_WEATHER)


def build_confirmation_suite():
    """The four confirmation datasets: check a change once, never tune on them."""

    return list(CONFIRMATION_DATASETS)
