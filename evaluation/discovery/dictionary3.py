"""Data dictionary for discovery pilot 3 (protocol version 3, final pilot).

Written before items were drawn. Sources (fetched from raw.githubusercontent.com unless noted):

- Seatbelts, airquality, swiss, trees: R `datasets` documentation, via Rdatasets
  (https://github.com/vincentarelbundock/Rdatasets, doc/datasets/*.html).
- Penguins: palmerpenguins documentation, via Rdatasets (doc/palmerpenguins/penguins.html).
- Tips: reshape2 documentation, via Rdatasets (doc/reshape2/tips.html).
- Auto MPG (UCI dataset 9) and Titanic (titanic3, Vanderbilt Biostatistics): their sites are
  outside this environment's network allowlist; the notes follow the benchmark's records in
  evaluation/real_world and are marked "not re-fetched".
- Practice tables (iris, geyser, car_crashes, healthexp) come from seaborn-data.

Controls built for this pilot (constructed, documented to raters as ordinary columns):
- swiss_coded: the swiss table with 999 written into fixed rows of four columns, documented as
  the missing-value code (see build_swiss_coded in pilot3.py).

Every column that any chart shows must have a description (checked at build: K1).
"""

from __future__ import annotations

from typing import Any

NOT_REFETCHED = "(source documentation not re-fetched)"

COLLECTION: dict[str, dict[str, str]] = {
    "auto_mpg": {
        "row": "One car model.",
        "period": "Model years 1970 to 1982.",
        "order": "Rows are in model-year order; within a year the order is not documented.",
        "selection": f"Car models from the 1983 ASA data exposition; 6 models have no horsepower {NOT_REFETCHED}.",
        "after_outcome": "Not applicable.",
    },
    "black_cherry_trees": {
        "row": "One felled black cherry tree.",
        "period": "Not documented (published 1953).",
        "order": "Rows are sorted by diameter (Girth); no time information.",
        "selection": "31 trees in the Allegheny National Forest, Pennsylvania.",
        "after_outcome": "Volume was measured after felling; Girth and Height before.",
    },
    "palmer_penguins": {
        "row": "One adult penguin, measured near Palmer Station, Antarctica.",
        "period": "Field seasons 2007, 2008 and 2009.",
        "order": "Rows are grouped by species, then island, then year.",
        "selection": "Nesting adults sampled by the Palmer Station LTER; 2 penguins have no measurements and 11 have no sex.",
        "after_outcome": "Not applicable.",
    },
    "restaurant_tips": {
        "row": "One restaurant bill (party) served by one waiter.",
        "period": "A few months in the early 1990s (the exact dates are not documented).",
        "order": "Rows are grouped by day of the week; within a day the order is not documented.",
        "selection": "Every tip that one waiter recorded at one restaurant: 244 bills.",
        "after_outcome": "The tip is given after the bill is known.",
    },
    "titanic3": {
        "row": "One passenger on the Titanic (crew are not included).",
        "period": "The April 1912 voyage.",
        "order": "Rows are sorted by passenger class, then by name; no time information.",
        "selection": f"1,309 passengers from the Encyclopedia Titanica-based titanic3 list {NOT_REFETCHED}.",
        "after_outcome": "survived is the outcome of the voyage; every other column was recorded before it.",
    },
    "seatbelts": {
        "row": "One month of road casualties in Great Britain.",
        "period": "January 1969 to December 1984, 192 months.",
        "order": "Rows are in month order.",
        "selection": "Every month in the period. Compulsory wearing of front seat belts began on 31 January 1983 (column law).",
        "after_outcome": "Not applicable.",
    },
    "airquality": {
        "row": "One day of air-quality and weather readings in New York.",
        "period": "1 May to 30 September 1973, 153 days.",
        "order": "Rows are in date order.",
        "selection": "Every day in the period; ozone is missing on 37 days and solar radiation on 7.",
        "after_outcome": "Not applicable.",
    },
    "swiss_coded": {
        "row": "One French-speaking province of Switzerland, about 1888.",
        "period": "About 1888 (Examination and Education are averages for 1887 to 1889).",
        "order": "Rows are in the source's province order; no time information.",
        "selection": "47 provinces. Some values are missing and are coded 999.",
        "after_outcome": "Not applicable.",
    },
    # practice
    "iris": {
        "row": "One iris flower.",
        "period": "Not documented (published 1936).",
        "order": "Rows are grouped by species.",
        "selection": "50 flowers of each of three species.",
        "after_outcome": "Not applicable.",
    },
    "geyser": {
        "row": "One eruption of the Old Faithful geyser.",
        "period": "Not documented.",
        "order": "Not documented.",
        "selection": "272 consecutive eruptions.",
        "after_outcome": "Not applicable.",
    },
    "car_crashes": {
        "row": "One US state (and DC).",
        "period": "Not documented (about 2012).",
        "order": "Alphabetical by state.",
        "selection": "All 50 states and DC.",
        "after_outcome": "Not applicable.",
    },
    "healthexp": {
        "row": "One country in one year (Japan only in this practice item).",
        "period": "1970 to 2020.",
        "order": "Year order.",
        "selection": "Six OECD countries; one shown.",
        "after_outcome": "Not applicable.",
    },
}

D = dict  # brevity in the table below

DICTIONARY: dict[str, dict[str, dict[str, Any]]] = {
    "auto_mpg": {
        "mpg": D(description="Fuel economy, miles per US gallon."),
        "cylinders": D(description="Number of cylinders.", order=[3, 4, 5, 6, 8]),
        "displacement": D(
            description="Engine displacement, cubic inches: the combined volume of the cylinders."
        ),
        "horsepower": D(
            description=f"Engine power, horsepower; missing for 6 models {NOT_REFETCHED}."
        ),
        "weight": D(description="Vehicle weight, pounds."),
        "acceleration": D(
            description="Time to accelerate from 0 to 60 mph, seconds (higher is slower)."
        ),
        "model_year": D(
            description="Model year, 70 to 82 (1970 to 1982).",
            order=list(range(70, 83)),
        ),
        "origin": D(description="Region of origin: usa, europe or japan."),
    },
    "black_cherry_trees": {
        "Girth": D(
            description="Trunk diameter in inches (labelled Girth in the source), measured 4 ft 6 in above the ground."
        ),
        "Height": D(description="Tree height, feet."),
        "Volume": D(
            description="Volume of timber, cubic feet, measured after felling."
        ),
    },
    "palmer_penguins": {
        "species": D(description="Species: Adelie, Chinstrap or Gentoo."),
        "island": D(
            description="Island in the Palmer Archipelago: Biscoe, Dream or Torgersen."
        ),
        "bill_length_mm": D(description="Bill length, millimetres."),
        "bill_depth_mm": D(description="Bill depth, millimetres."),
        "flipper_length_mm": D(description="Flipper length, millimetres."),
        "body_mass_g": D(description="Body mass, grams."),
        "sex": D(description="Sex: female or male (missing for 11 penguins)."),
        "year": D(
            description="Study year: 2007, 2008 or 2009.", order=[2007, 2008, 2009]
        ),
    },
    "restaurant_tips": {
        "total_bill": D(description="Total bill, US dollars (before the tip)."),
        "tip": D(description="Tip, US dollars."),
        "sex": D(description="Sex of the person who paid: Female or Male."),
        "smoker": D(description="Whether the party included smokers: No or Yes."),
        "day": D(
            description="Day of the week: Thur, Fri, Sat or Sun (the waiter's working days).",
            order=["Thur", "Fri", "Sat", "Sun"],
        ),
        "time": D(description="Meal: Lunch or Dinner.", order=["Lunch", "Dinner"]),
        "size": D(
            description="Number of people in the party.", order=[1, 2, 3, 4, 5, 6]
        ),
    },
    "titanic3": {
        "pclass": D(description="Passenger class: 1 (first), 2 or 3.", order=[1, 2, 3]),
        "survived": D(description="Survived the sinking: 1 yes, 0 no.", order=[0, 1]),
        "sex": D(description="Sex: female or male."),
        "age": D(
            description="Age, years; fractions for infants; missing for 263 passengers."
        ),
        "sibsp": D(description="Number of siblings or spouses aboard."),
        "parch": D(description="Number of parents or children aboard."),
        "fare": D(
            description="Ticket fare, British pounds (1912); 0 for 17 passengers who travelled free (a real value, not a code). One ticket's fare covers everyone on it."
        ),
        "embarked": D(
            description="Port where the passenger boarded: C Cherbourg, Q Queenstown, S Southampton."
        ),
    },
    "seatbelts": {
        "date": D(description="Month (first day of the month)."),
        "DriversKilled": D(description="Car drivers killed that month."),
        "drivers": D(
            description="Car drivers killed or seriously injured that month (includes DriversKilled)."
        ),
        "front": D(
            description="Front-seat passengers killed or seriously injured that month."
        ),
        "rear": D(
            description="Rear-seat passengers killed or seriously injured that month."
        ),
        "kms": D(
            description="Distance driven that month (units not documented; kilometres in the source)."
        ),
        "PetrolPrice": D(
            description="Petrol price that month (real terms; units not documented)."
        ),
        "VanKilled": D(
            description="Van ('light goods vehicle') drivers killed that month."
        ),
        "law": D(
            description="1 if the seat-belt law was in effect that month, else 0."
        ),
    },
    "airquality": {
        "date": D(description="Date (1973)."),
        "Ozone": D(
            description="Mean ozone, parts per billion, 13:00 to 15:00 at Roosevelt Island."
        ),
        "Solar.R": D(
            description="Solar radiation, langleys, 4000 to 7700 angstroms, 08:00 to 12:00 in Central Park."
        ),
        "Wind": D(
            description="Average wind speed, miles per hour, at 07:00 and 10:00 at LaGuardia Airport."
        ),
        "Temp": D(
            description="Maximum daily temperature, degrees Fahrenheit, at LaGuardia Airport."
        ),
    },
    "swiss_coded": {
        "Fertility": D(
            description="Standardized fertility measure (I_g), scaled 0 to 100."
        ),
        "Agriculture": D(description="Percent of males working in agriculture."),
        "Examination": D(
            description="Percent of army draftees receiving the highest mark on the army examination. 999 marks a missing value.",
            missing_codes=[999],
        ),
        "Education": D(
            description="Percent of draftees with education beyond primary school. 999 marks a missing value.",
            missing_codes=[999],
        ),
        "Catholic": D(
            description="Percent Catholic (as opposed to Protestant). 999 marks a missing value.",
            missing_codes=[999],
        ),
        "Infant.Mortality": D(
            description="Live births that die within one year, percent. 999 marks a missing value.",
            missing_codes=[999],
        ),
    },
    # practice
    "iris": {
        "petal_length": D(description="Petal length, cm."),
        "petal_width": D(description="Petal width, cm."),
    },
    "geyser": {
        "duration": D(description="Duration of the eruption, minutes."),
        "waiting": D(description="Waiting time before this eruption, minutes."),
    },
    "car_crashes": {
        "total": D(description="Drivers in fatal collisions per billion miles."),
        "alcohol": D(
            description="Drivers in fatal collisions per billion miles who were alcohol-impaired (part of total)."
        ),
    },
    "healthexp": {
        "Year": D(description="Year."),
        "Spending_USD": D(
            description="Health spending per person, US dollars (nominal)."
        ),
        "Life_Expectancy": D(description="Life expectancy at birth, years."),
    },
}

# Time-ordered tables: detrending window in rows (about a month for daily data; 13 months for monthly).
TIME_ORDERED: dict[str, dict[str, Any]] = {
    "seatbelts": {
        "time": "date",
        "window": 13,
        "group": None,
        "hourly": False,
        "trend_label": "13-month trend",
        "zone": "calendar months",
    },
    "airquality": {
        "time": "date",
        "window": 31,
        "group": None,
        "hourly": False,
        "trend_label": "month-long trend",
        "zone": "local dates (New York)",
    },
}

TITLES = {
    "auto_mpg": "Auto MPG: 398 car models, 1970 to 1982",
    "black_cherry_trees": "Black cherry trees: 31 felled trees",
    "palmer_penguins": "Palmer penguins: 344 adult penguins, Antarctica, 2007 to 2009",
    "restaurant_tips": "Restaurant tips: 244 bills served by one waiter",
    "titanic3": "Titanic: 1,309 passengers",
    "seatbelts": "Road casualties in Great Britain: monthly, 1969 to 1984",
    "airquality": "New York air quality: daily, May to September 1973",
    "swiss_coded": "Swiss provinces: fertility and social indicators, about 1888",
    "iris": "Iris: 150 flowers",
    "geyser": "Old Faithful geyser: 272 eruptions",
    "car_crashes": "Car crashes: US states",
    "healthexp": "Health expenditure: Japan, 1970 to 2020",
}

# Sentinel-screen review, written after running pilot3.sentinel_screen and before drawing items.
SCREEN_REVIEW: dict[str, str] = {
    "auto_mpg": "No candidates.",
    "black_cherry_trees": "No candidates.",
    "palmer_penguins": "No candidates (missing values are blank, not coded).",
    "restaurant_tips": "No candidates.",
    "titanic3": "sibsp = 0 and parch = 0 are real counts. fare = 0 (17 rows) is a real value: these passengers travelled free. fare = 512.33 (4 rows) stands apart but is real (the most expensive first-class tickets); kept, and the fare axis is cut above 263 with a note.",
    "seatbelts": "VanKilled = 9 is a real count.",
    "airquality": "Ozone = 9 is a real reading.",
    "swiss_coded": "999 in Examination, Education, Catholic and Infant.Mortality is the constructed missing-value code (frozen as a code). Examination = 9 and Education = 9 are real percentages. Education = 53 stands apart but is a real value (Geneva).",
}

# Axis cuts for real values that stand apart (rule K2): (dataset, column) -> upper limit shown.
AXIS_CUTS: dict[tuple[str, str], float] = {("titanic3", "fare"): 263.0}
