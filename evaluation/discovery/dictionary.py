"""Data dictionary for the discovery-labelling pilot.

Written from each dataset's source documentation before the pool was drawn.
Raters see `description`; `missing_codes` feeds check H2 and
`after_outcome` feeds check H3.
"""

from __future__ import annotations

from typing import Any

DICTIONARY: dict[str, dict[str, dict[str, Any]]] = {
    "us_economics": {
        "date": {
            "description": "Month of the observation (monthly, July 1967 to April 2015)."
        },
        "pce": {
            "description": "Personal consumption expenditures, billions of US dollars (not adjusted for inflation)."
        },
        "pop": {"description": "Total US population, thousands."},
        "psavert": {
            "description": "Personal savings rate, percent of disposable income."
        },
        "uempmed": {"description": "Median duration of unemployment, weeks."},
        "unemploy": {"description": "Number of unemployed people, thousands."},
    },
    "pima_diabetes": {
        "Pregnancies": {"description": "Number of times pregnant."},
        "Glucose": {
            "description": "Plasma glucose two hours into an oral glucose tolerance test, mg/dL. A value of 0 is physically impossible and marks a missing measurement.",
            "missing_codes": [0],
        },
        "BloodPressure": {
            "description": "Diastolic blood pressure, mm Hg. A value of 0 marks a missing measurement.",
            "missing_codes": [0],
        },
        "SkinThickness": {
            "description": "Triceps skin-fold thickness, mm. A value of 0 marks a missing measurement.",
            "missing_codes": [0],
        },
        "Insulin": {
            "description": "Two-hour serum insulin, micro-units per mL. A value of 0 marks a missing measurement.",
            "missing_codes": [0],
        },
        "BMI": {
            "description": "Body mass index, kg/m². A value of 0 marks a missing measurement.",
            "missing_codes": [0],
        },
        "DiabetesPedigreeFunction": {
            "description": "Diabetes pedigree function: a score summarising diabetes in the woman's relatives."
        },
        "Age": {"description": "Age, years (all women are 21 or older)."},
        "Outcome": {
            "description": "1 if the woman was diagnosed with diabetes (within five years of the exam), else 0."
        },
    },
    "uci_bank_marketing": {
        "age": {"description": "Client's age, years."},
        "job": {
            "description": "Type of job. 'unknown' marks a missing value.",
            "missing_codes": ["unknown"],
        },
        "marital": {"description": "Marital status (divorced includes widowed)."},
        "education": {
            "description": "Education level. 'unknown' marks a missing value.",
            "missing_codes": ["unknown"],
        },
        "default": {"description": "Whether the client has credit in default."},
        "balance": {"description": "Average yearly account balance, euros."},
        "housing": {"description": "Whether the client has a housing loan."},
        "loan": {"description": "Whether the client has a personal loan."},
        "contact": {
            "description": "How the client was contacted (cellular, telephone). 'unknown' marks a missing value.",
            "missing_codes": ["unknown"],
        },
        "day": {"description": "Day of the month of the last contact."},
        "month": {"description": "Month of the last contact."},
        "campaign": {
            "description": "Number of contacts with this client during this campaign, including the last one."
        },
        "pdays": {
            "description": "Days since the client was last contacted in a previous campaign; -1 means the client was not contacted before.",
            "missing_codes": [-1],
        },
        "previous": {
            "description": "Number of contacts with this client before this campaign."
        },
        "poutcome": {
            "description": "Outcome of the previous campaign (failure, other, success). 'unknown' marks a missing value, mostly clients not contacted before.",
            "missing_codes": ["unknown"],
        },
        "y": {
            "description": "Whether the client subscribed to a term deposit (the campaign's goal)."
        },
    },
    # Practice datasets (seaborn-data), outside the benchmark.
    "iris": {
        "petal_length": {"description": "Petal length, cm."},
        "petal_width": {"description": "Petal width, cm."},
    },
    "exercise": {
        "Unnamed: 0": {
            "description": "Column written by pandas when the table was saved: the original row index."
        },
        "pulse": {
            "description": "Pulse, beats per minute, measured after the exercise."
        },
    },
    "mpg": {
        "weight": {"description": "Car weight, pounds."},
        "mpg": {"description": "Fuel economy, miles per US gallon."},
    },
}

TIME_ORDERED = {"us_economics": "date"}

DATASET_TITLES = {
    "us_economics": "US Economics: monthly US economic series, 1967 to 2015 (FRED, via ggplot2)",
    "pima_diabetes": "Pima Diabetes: 768 women of Pima heritage aged 21+, medical measurements and diabetes diagnosis",
    "uci_bank_marketing": "Bank Marketing: 45,211 clients called in a Portuguese bank's term-deposit campaign",
    "iris": "Iris: 150 iris flowers of three species",
    "exercise": "Exercise: pulse of 30 people at three times, by diet and kind of exercise",
    "mpg": "Auto MPG: 398 car models, 1970 to 1982",
}
