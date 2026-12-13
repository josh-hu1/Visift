"""Data dictionary for discovery pilot 2 (protocol version 2).

Written from source documentation before the pool was drawn. Sources:

- Bike Sharing: UCI dataset 275 readme (Fanaee-T 2013),
  https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset . The UCI
  site is outside this environment's network allowlist, so the readme was
  not re-fetched; the column notes follow the readme as recorded in
  evaluation/real_world (expectations and README) and are marked so.
- NYC Weather 2013: nycflights13 `weather` documentation,
  https://github.com/tidyverse/nycflights13/blob/main/R/weather.R
  (ASOS data from the Iowa Environmental Mesonet).
- Diamonds: ggplot2 `diamonds` documentation,
  https://github.com/tidyverse/ggplot2/blob/main/R/data.R
- Cars93: MASS `Cars93` documentation (Lock 1993, JSE 1(1)),
  https://github.com/cran/MASS/blob/master/man/Cars93.Rd

Sentinel-screen review (candidates from pilot2.sentinel_screen, each
checked against the sources above): see SCREEN_REVIEW.
"""

from __future__ import annotations

from typing import Any

COLLECTION: dict[str, dict[str, str]] = {
    "uci_bike_sharing_day": {
        "row": "One day of Capital Bikeshare (Washington, DC) rentals.",
        "period": "1 January 2011 to 31 December 2012, 731 days.",
        "order": "Rows are in date order, one per day.",
        "selection": "Every day in the period. Weather columns come from a separate weather source joined by date (UCI readme, not re-fetched).",
        "after_outcome": "None. The rental count cnt is the sum of casual and registered rentals; those two columns were removed for the benchmark.",
    },
    "nyc_weather_2013": {
        "row": "One hourly weather observation at one of three New York airports (EWR, JFK, LGA).",
        "period": "1 January to 30 December 2013 (UTC), about 8,700 hours per airport.",
        "order": "Rows are grouped by airport, then in time order within each airport. Each airport is its own hourly time series.",
        "selection": "Automated ASOS station reports (Iowa Environmental Mesonet). Some hours are missing; wind gust is recorded only when gusts occur.",
        "after_outcome": "Not applicable.",
    },
    "diamonds": {
        "row": "One round-cut diamond.",
        "period": "Not documented.",
        "order": "Rows are sorted by price, then other columns; the order carries no time information.",
        "selection": "Not documented beyond 'almost 54,000 diamonds'.",
        "after_outcome": "Not applicable.",
    },
    "cars93": {
        "row": "One 1993 passenger car model on sale in the USA.",
        "period": "Model year 1993.",
        "order": "Alphabetical by manufacturer and model; no time information.",
        "selection": "Chosen at random from 1993 models listed in both Consumer Reports and the PACE Buying Guide; pickups and SUVs excluded; duplicate badge-engineered models listed once.",
        "after_outcome": "Not applicable.",
    },
    # practice
    "flights": {
        "row": "One month of airline passengers.",
        "period": "1949 to 1960.",
        "order": "Time order.",
        "selection": "All months.",
        "after_outcome": "Not applicable.",
    },
    "healthexp": {
        "row": "One country in one year.",
        "period": "1970 to 2020.",
        "order": "By year, then country.",
        "selection": "Six OECD countries.",
        "after_outcome": "Not applicable.",
    },
    "planets": {
        "row": "One exoplanet.",
        "period": "Discovered 1989 to 2014.",
        "order": "By detection method.",
        "selection": "Exoplanets listed by NASA up to 2014.",
        "after_outcome": "Not applicable.",
    },
    "exercise": {
        "row": "One pulse reading for one person at one time point.",
        "period": "Not documented.",
        "order": "Grouped by kind of exercise (rest, walking, running), then person.",
        "selection": "30 people, 3 readings each.",
        "after_outcome": "Not applicable.",
    },
    "mpg": {
        "row": "One car model.",
        "period": "Model years 1970 to 1982.",
        "order": "By model year.",
        "selection": "Car models from the UCI Auto MPG data.",
        "after_outcome": "Not applicable.",
    },
}

DICTIONARY: dict[str, dict[str, dict[str, Any]]] = {
    "uci_bike_sharing_day": {
        "dteday": {"description": "Date."},
        "season": {
            "description": "Season code 1 to 4 (the readme labels 1 as spring, but 1 January falls in season 1, so 1 is roughly winter)."
        },
        "yr": {"description": "Year: 0 = 2011, 1 = 2012."},
        "mnth": {"description": "Month, 1 to 12."},
        "holiday": {"description": "1 if the day is a public holiday."},
        "weekday": {"description": "Day of week, 0 = Sunday to 6 = Saturday."},
        "workingday": {
            "description": "1 if the day is neither a weekend nor a holiday, else 0. Defined from weekday and holiday."
        },
        "weathersit": {
            "description": "Weather type: 1 clear or partly cloudy, 2 mist or cloudy, 3 light rain or snow, 4 heavy rain or snow."
        },
        "temp": {
            "description": "Temperature in Celsius, normalised: divided by 41 (the readme's maximum)."
        },
        "atemp": {
            "description": "'Feels-like' temperature in Celsius, normalised: divided by 50. Computed from temperature, humidity and wind."
        },
        "hum": {"description": "Relative humidity, divided by 100."},
        "windspeed": {"description": "Wind speed, divided by 67."},
        "cnt": {"description": "Total bike rentals that day (casual plus registered)."},
    },
    "nyc_weather_2013": {
        "origin": {"description": "Weather station: EWR, JFK or LGA airport."},
        "month": {"description": "Month of the observation (local time)."},
        "day": {"description": "Day of the month."},
        "hour": {"description": "Hour of the day, 0 to 23 (local time)."},
        "time_hour": {"description": "Date and hour of the observation."},
        "temp": {"description": "Temperature, °F."},
        "dewp": {
            "description": "Dew point, °F: the temperature at which the air would be saturated."
        },
        "humid": {
            "description": "Relative humidity, percent. Computed from temperature and dew point."
        },
        "wind_dir": {
            "description": "Wind direction, degrees. 0 is reported when the wind is calm (speed 0), meaning no direction.",
            "missing_codes": [0],
            "code_condition": "wind_speed == 0",
        },
        "wind_speed": {"description": "Wind speed, mph."},
        "wind_gust": {
            "description": "Wind gust speed, mph. Recorded only when gusts occur; blank otherwise."
        },
        "precip": {"description": "Precipitation that hour, inches."},
        "pressure": {"description": "Sea-level pressure, millibars."},
        "visib": {"description": "Visibility, miles (reports cap at 10)."},
    },
    "diamonds": {
        "carat": {"description": "Weight, carats."},
        "cut": {"description": "Cut quality: Fair, Good, Very Good, Premium, Ideal."},
        "color": {"description": "Colour, D (best) to J (worst)."},
        "clarity": {
            "description": "Clarity: I1 (worst), SI2, SI1, VS2, VS1, VVS2, VVS1, IF (best)."
        },
        "depth": {"description": "Total depth percentage, defined as 2 × z / (x + y)."},
        "table": {
            "description": "Width of the top of the diamond relative to its widest point, percent."
        },
        "price": {"description": "Price, US dollars."},
        "x": {
            "description": "Length, mm. A value of 0 marks a missing measurement.",
            "missing_codes": [0],
        },
        "y": {
            "description": "Width, mm. A value of 0 marks a missing measurement.",
            "missing_codes": [0],
        },
        "z": {
            "description": "Depth, mm. A value of 0 marks a missing measurement.",
            "missing_codes": [0],
        },
    },
    "cars93": {
        "Manufacturer": {"description": "Manufacturer."},
        "Type": {"description": "Type: Small, Sporty, Compact, Midsize, Large, Van."},
        "Min.Price": {"description": "Price of a basic version, $1,000."},
        "Price": {
            "description": "Midrange price, $1,000: defined as the average of Min.Price and Max.Price."
        },
        "Max.Price": {"description": "Price of a premium version, $1,000."},
        "MPG.city": {"description": "City fuel economy, miles per US gallon (EPA)."},
        "MPG.highway": {
            "description": "Highway fuel economy, miles per US gallon (EPA)."
        },
        "AirBags": {
            "description": "Standard air bags: driver only, or driver & passenger. Cars with none show as blank, because the file's 'None' is read as missing."
        },
        "EngineSize": {"description": "Engine size, litres."},
        "Horsepower": {"description": "Maximum horsepower."},
        "RPM": {"description": "Revolutions per minute at maximum horsepower."},
        "Fuel.tank.capacity": {"description": "Fuel tank capacity, US gallons."},
        "Passengers": {"description": "Passenger capacity."},
        "Length": {"description": "Length, inches."},
        "Wheelbase": {"description": "Wheelbase, inches."},
        "Width": {"description": "Width, inches."},
        "Weight": {"description": "Weight, pounds."},
        "Origin": {"description": "USA or non-USA company."},
    },
    # practice (seaborn-data)
    "exercise": {
        "Unnamed: 0": {
            "description": "Column written by pandas when the table was saved: the original row index."
        },
        "pulse": {"description": "Pulse, beats per minute."},
    },
    "flights": {
        "date": {"description": "Month."},
        "year": {"description": "Year."},
        "passengers": {"description": "Airline passengers that month, thousands."},
    },
    "healthexp": {
        "Spending_USD": {
            "description": "Health spending per person, US dollars (nominal)."
        },
        "Life_Expectancy": {"description": "Life expectancy at birth, years."},
    },
    "planets": {
        "orbital_period": {"description": "Orbital period, days."},
        "distance": {"description": "Distance from Earth, parsecs."},
    },
    "mpg": {
        "displacement": {"description": "Engine displacement, cubic inches."},
        "cylinders": {"description": "Number of cylinders."},
    },
}

TIME_ORDERED: dict[str, dict[str, Any]] = {
    "uci_bike_sharing_day": {
        "time": "dteday",
        "window": 31,
        "group": None,
        "hourly": False,
    },
    "nyc_weather_2013": {
        "time": "time_hour",
        "window": 744,
        "group": "origin",
        "hourly": True,
    },
}

TITLES = {
    "uci_bike_sharing_day": "Bike Sharing: daily Capital Bikeshare rentals and weather, Washington DC, 2011 to 2012",
    "nyc_weather_2013": "NYC Weather 2013: hourly weather at three New York airports",
    "diamonds": "Diamonds: price and attributes of about 54,000 round-cut diamonds",
    "cars93": "Cars93: 93 car models on sale in the USA in 1993",
    "flights": "Flights: monthly airline passengers, 1949 to 1960",
    "healthexp": "Health expenditure: six OECD countries, 1970 to 2020",
    "planets": "Planets: exoplanets discovered up to 2014",
    "mpg": "Auto MPG: car models, 1970 to 1982",
    "exercise": "Exercise: pulse of 30 people at three times, by diet and kind of exercise",
}

SCREEN_REVIEW = {
    "uci_bike_sharing_day": "yr = 0, holiday = 0, weekday = 0, workingday = 0 and mnth = 9 are real values (codes for a year, a flag, Sunday, a month). No missing codes.",
    "nyc_weather_2013": "wind_dir = 0 occurs exactly when wind_speed = 0: ASOS reports calm wind with direction 0, so it is a code for 'no direction' and is frozen as one. wind_speed = 0, precip = 0, hour = 0, month/day/hour = 9 and visib = 9 are real values.",
    "diamonds": "No candidate reached 1% of rows. x, y, z = 0 (8, 7 and 20 rows) are impossible dimensions and are frozen as codes from the documentation; H2 does not run on them because they are under 1% of rows.",
    "cars93": "Wheelbase = 99, Luggage.room = 9, Min.Price/Price = 9 and rownames = 9 are real values. AirBags 'None' is read as missing by pandas, which the screen cannot see; recorded in the column description.",
}
