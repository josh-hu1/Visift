"""
Held-out real-world datasets, added in December 2026.

These four datasets and their 20 expected insights were written down and
committed before Visift was ever run on them (see
evaluation/real_world/holdout_preregistration.md). They are kept apart from
the original four datasets in expectations.py so that the original headline
numbers stay comparable over time, and so that future scoring changes can
be checked on data they were not developed on.

Each expected insight comes from the dataset's documentation or a well-known
published analysis of it, not from Visift's output. Nothing here may be
added, removed or reworded because of how Visift ranked it.
"""

from evaluation.real_world.expectations import (
    ExpectedInsight,
    ExpectedSemanticType,
    RealWorldDataset,
)

# ==================================================
# RESTAURANT TIPS
# ==================================================

TIPS = RealWorldDataset(
    name="restaurant_tips",
    target="tip",
    target_source=(
        "The dataset was collected to study tipping: the tip is the response "
        "and the bill, party and visit describe it (Bryant and Smith 1995)."
    ),
    filename="tips.csv",
    domain="hospitality",
    source="https://github.com/mwaskom/seaborn-data (tips.csv)",
    license_name=(
        "Redistributed with seaborn (BSD-3-Clause) and R's reshape2 package; "
        "first published by Bryant and Smith (1995)"
    ),
    citation=(
        "Bryant, P. G. and Smith, M. A. (1995). Practical Data Analysis: "
        "Case Studies in Business Statistics. Homewood, IL: Richard D. Irwin."
    ),
    description=(
        "244 tables served by one waiter over a few months: total bill, tip, "
        "the payer's sex, smoking section, day, meal and party size."
    ),
    expected_insights=(
        ExpectedInsight(
            name="tip_vs_total_bill",
            variables=("total_bill", "tip"),
            acceptable_charts=("scatter",),
            rationale=(
                "Tips rise with the bill. This is the dataset's central "
                "relationship in Bryant and Smith (1995) and in Cook and "
                "Swayne's (2007) analysis, which also notes that the spread "
                "of tips grows with the bill."
            ),
        ),
        ExpectedInsight(
            name="tip_distribution",
            variables=("tip",),
            acceptable_charts=("histogram",),
            required_x="tip",
            rationale=(
                "Tips are right-skewed and bunch at whole and half dollars "
                "because people round them; Cook and Swayne (2007) use this "
                "dataset to show how a histogram's bin width reveals the "
                "rounding."
            ),
        ),
        ExpectedInsight(
            name="party_size_vs_total_bill",
            variables=("size", "total_bill"),
            acceptable_charts=("scatter", "box", "bar"),
            rationale=(
                "Larger parties run up larger bills, which is why party size "
                "is the usual second explanatory variable for tips in "
                "analyses of this dataset."
            ),
        ),
        ExpectedInsight(
            name="day_vs_meal",
            variables=("day", "time"),
            acceptable_charts=("heatmap",),
            rationale=(
                "Day and meal are tied by how the data were collected: "
                "Thursday visits are lunches and weekend visits are dinners, "
                "so a 'day effect' on tips cannot be read apart from the meal."
            ),
        ),
    ),
    expected_semantics=(
        ExpectedSemanticType(
            column="total_bill",
            acceptable_types=("numeric_continuous",),
            rationale="The bill is an amount in dollars and cents.",
        ),
        ExpectedSemanticType(
            column="tip",
            acceptable_types=("numeric_continuous",),
            rationale="The tip is an amount in dollars and cents.",
        ),
        ExpectedSemanticType(
            column="sex",
            acceptable_types=("categorical", "boolean"),
            rationale="The payer's sex is recorded as Male or Female.",
        ),
        ExpectedSemanticType(
            column="smoker",
            acceptable_types=("boolean", "categorical"),
            rationale="Smoking section is recorded as Yes or No.",
        ),
        ExpectedSemanticType(
            column="day",
            acceptable_types=("categorical", "ordinal", "temporal"),
            rationale="Day of the week, as Thur, Fri, Sat or Sun.",
        ),
        ExpectedSemanticType(
            column="time",
            acceptable_types=("categorical", "boolean"),
            rationale="The meal, as Lunch or Dinner.",
        ),
        ExpectedSemanticType(
            column="size",
            acceptable_types=("numeric_discrete", "ordinal", "categorical"),
            rationale="Party size is a small count from 1 to 6.",
        ),
    ),
    preprocessing_notes="The file is used exactly as distributed.",
)


# ==================================================
# DIAMONDS
# ==================================================

DIAMONDS = RealWorldDataset(
    name="diamonds",
    target="price",
    target_source=(
        "The dataset documents the prices and attributes of diamonds; "
        "Wickham and Grolemund (2017) model price as the response."
    ),
    filename="diamonds.csv",
    domain="retail pricing",
    source="https://github.com/mwaskom/seaborn-data (diamonds.csv, a copy of ggplot2::diamonds)",
    license_name="Distributed with ggplot2 (MIT) and seaborn (BSD-3-Clause)",
    citation=(
        "Wickham, H. (2016). ggplot2: Elegant Graphics for Data Analysis. "
        "Springer. Findings from Wickham, H. and Grolemund, G. (2017). "
        "R for Data Science. O'Reilly."
    ),
    description=(
        "Price and attributes of about 54,000 round-cut diamonds: carat, "
        "cut, color, clarity, depth, table and the x, y, z dimensions in mm."
    ),
    expected_insights=(
        ExpectedInsight(
            name="price_vs_carat",
            variables=("carat", "price"),
            acceptable_charts=("scatter",),
            rationale=(
                "Weight is the single most important factor for price "
                "(Wickham and Grolemund 2017), in a strong, curved relationship."
            ),
        ),
        ExpectedInsight(
            name="carat_distribution",
            variables=("carat",),
            acceptable_charts=("histogram",),
            required_x="carat",
            rationale=(
                "Carat is right-skewed and spikes at whole carats and common "
                "fractions; Wickham and Grolemund (2017) use it to ask why."
            ),
        ),
        ExpectedInsight(
            name="price_by_cut",
            variables=("cut", "price"),
            acceptable_charts=("box", "bar"),
            required_x="cut",
            required_y="price",
            rationale=(
                "Lower-quality cuts have higher typical prices, the paradox "
                "Wickham and Grolemund (2017) explain through weight."
            ),
        ),
        ExpectedInsight(
            name="price_by_color",
            variables=("color", "price"),
            acceptable_charts=("box", "bar"),
            required_x="color",
            required_y="price",
            rationale=(
                "The worst color grade (J) has the highest typical price, the "
                "same weight-driven paradox as cut (Wickham and Grolemund 2017)."
            ),
        ),
        ExpectedInsight(
            name="carat_by_cut",
            variables=("cut", "carat"),
            acceptable_charts=("box", "bar"),
            required_x="cut",
            required_y="carat",
            rationale=(
                "Lower-quality cuts are heavier on average, which is how "
                "weight explains the cut-price paradox (Wickham and "
                "Grolemund 2017 pose this as the question to answer)."
            ),
        ),
        ExpectedInsight(
            name="width_unusual_values",
            variables=("y",),
            acceptable_charts=("histogram",),
            required_x="y",
            rationale=(
                "The y dimension has impossible values: zeros and widths "
                "around 32 and 59 mm, which Wickham and Grolemund (2017) use "
                "as their example of unusual values to find and handle."
            ),
        ),
    ),
    expected_semantics=(
        ExpectedSemanticType(
            column="carat",
            acceptable_types=("numeric_continuous",),
            rationale="Weight in carats.",
        ),
        ExpectedSemanticType(
            column="cut",
            acceptable_types=("ordinal", "categorical"),
            rationale="Cut quality from Fair to Ideal, an ordered grade.",
        ),
        ExpectedSemanticType(
            column="color",
            acceptable_types=("ordinal", "categorical"),
            rationale="Color grade from D (best) to J (worst), an ordered grade.",
        ),
        ExpectedSemanticType(
            column="clarity",
            acceptable_types=("ordinal", "categorical"),
            rationale="Clarity grade from I1 to IF, an ordered grade.",
        ),
        ExpectedSemanticType(
            column="depth",
            acceptable_types=("numeric_continuous",),
            rationale="Total depth percentage.",
        ),
        ExpectedSemanticType(
            column="table",
            acceptable_types=("numeric_continuous",),
            rationale="Width of the top relative to the widest point.",
        ),
        ExpectedSemanticType(
            column="price",
            acceptable_types=("numeric_continuous", "numeric_discrete"),
            rationale="Price in whole US dollars.",
        ),
        ExpectedSemanticType(
            column="x",
            acceptable_types=("numeric_continuous",),
            rationale="Length in mm.",
        ),
        ExpectedSemanticType(
            column="y",
            acceptable_types=("numeric_continuous",),
            rationale="Width in mm.",
        ),
        ExpectedSemanticType(
            column="z",
            acceptable_types=("numeric_continuous",),
            rationale="Depth in mm.",
        ),
    ),
    preprocessing_notes="The file is used exactly as distributed.",
)


# ==================================================
# AUTO MPG
# ==================================================

AUTO_MPG = RealWorldDataset(
    name="auto_mpg",
    target="mpg",
    target_source=(
        "UCI documents the dataset as predicting city-cycle fuel "
        "consumption in miles per gallon."
    ),
    filename="auto_mpg.csv",
    domain="automotive",
    source=(
        "https://github.com/mwaskom/seaborn-data (mpg.csv, a copy of UCI "
        "Auto MPG with origin written out)"
    ),
    license_name="UCI Machine Learning Repository, CC BY 4.0",
    citation=(
        "Quinlan, R. (1993). Auto MPG [Dataset]. UCI Machine Learning "
        "Repository. https://doi.org/10.24432/C5859H. Findings from James, "
        "G., Witten, D., Hastie, T. and Tibshirani, R. (2021). An "
        "Introduction to Statistical Learning, 2nd ed. Springer."
    ),
    description=(
        "398 car models from 1970 to 1982: fuel economy, cylinders, engine "
        "displacement, horsepower, weight, acceleration, model year, origin "
        "and name."
    ),
    expected_insights=(
        ExpectedInsight(
            name="mpg_vs_weight",
            variables=("weight", "mpg"),
            acceptable_charts=("scatter",),
            rationale="Heavier cars get fewer miles per gallon, strongly.",
        ),
        ExpectedInsight(
            name="mpg_vs_horsepower",
            variables=("horsepower", "mpg"),
            acceptable_charts=("scatter",),
            rationale=(
                "More horsepower means fewer miles per gallon, in a curved "
                "relationship; James et al. (2021) use it as their example "
                "of a non-linear fit."
            ),
        ),
        ExpectedInsight(
            name="mpg_by_cylinders",
            variables=("cylinders", "mpg"),
            acceptable_charts=("box", "bar", "scatter"),
            rationale=(
                "Four-cylinder cars get far better mileage than six- and "
                "eight-cylinder cars."
            ),
        ),
        ExpectedInsight(
            name="mpg_by_origin",
            variables=("origin", "mpg"),
            acceptable_charts=("box", "bar"),
            required_x="origin",
            required_y="mpg",
            rationale=(
                "Japanese and European cars get better mileage than American "
                "cars; origin is one of the predictors in James et al.'s "
                "(2021) Auto exercises."
            ),
        ),
        ExpectedInsight(
            name="mpg_by_model_year",
            variables=("model_year", "mpg"),
            acceptable_charts=("line", "scatter", "box", "bar"),
            rationale=(
                "Mileage improves from 1970 to 1982, after the oil crises; "
                "year has a clear positive effect in James et al.'s (2021) "
                "regressions on this data."
            ),
        ),
        ExpectedInsight(
            name="mpg_distribution",
            variables=("mpg",),
            acceptable_charts=("histogram",),
            required_x="mpg",
            rationale=(
                "The outcome itself is right-skewed: most cars get under 30 "
                "miles per gallon, with a tail of economical models."
            ),
        ),
    ),
    expected_semantics=(
        ExpectedSemanticType(
            column="mpg",
            acceptable_types=("numeric_continuous",),
            rationale="Miles per gallon.",
        ),
        ExpectedSemanticType(
            column="cylinders",
            acceptable_types=("numeric_discrete", "ordinal", "categorical"),
            rationale="Number of cylinders: 3, 4, 5, 6 or 8.",
        ),
        ExpectedSemanticType(
            column="displacement",
            acceptable_types=("numeric_continuous",),
            rationale="Engine displacement in cubic inches.",
        ),
        ExpectedSemanticType(
            column="horsepower",
            acceptable_types=("numeric_continuous", "numeric_discrete"),
            rationale="Engine horsepower, with a few values missing.",
        ),
        ExpectedSemanticType(
            column="weight",
            acceptable_types=("numeric_continuous", "numeric_discrete"),
            rationale="Weight in pounds, recorded as whole numbers.",
        ),
        ExpectedSemanticType(
            column="acceleration",
            acceptable_types=("numeric_continuous",),
            rationale="Seconds from 0 to 60 mph.",
        ),
        ExpectedSemanticType(
            column="model_year",
            acceptable_types=("temporal", "numeric_discrete", "ordinal"),
            rationale="Model year as two digits, 70 to 82.",
        ),
        ExpectedSemanticType(
            column="origin",
            acceptable_types=("categorical",),
            rationale="Region of origin: usa, europe or japan.",
        ),
        ExpectedSemanticType(
            column="name",
            acceptable_types=("identifier", "text", "categorical"),
            rationale="Car model name, nearly unique per row.",
        ),
    ),
    preprocessing_notes="The file is used exactly as distributed.",
)


# ==================================================
# PIMA INDIANS DIABETES
# ==================================================

PIMA = RealWorldDataset(
    name="pima_diabetes",
    target="Outcome",
    target_source=(
        "The dataset was assembled to forecast the onset of diabetes "
        "(Smith et al. 1988); Outcome records it."
    ),
    filename="pima_diabetes.csv",
    domain="health",
    source=(
        "https://github.com/plotly/datasets (diabetes.csv, a copy of the "
        "Pima Indians Diabetes data from the UCI repository)"
    ),
    license_name=(
        "Originally from the National Institute of Diabetes and Digestive "
        "and Kidney Diseases; distributed via UCI and Kaggle (CC0)"
    ),
    citation=(
        "Smith, J. W., Everhart, J. E., Dickson, W. C., Knowler, W. C. and "
        "Johannes, R. S. (1988). Using the ADAP learning algorithm to "
        "forecast the onset of diabetes mellitus. Proceedings of the Annual "
        "Symposium on Computer Application in Medical Care, 261-265."
    ),
    description=(
        "768 women of Pima Indian heritage aged 21 or older: pregnancies, "
        "plasma glucose, blood pressure, skin fold thickness, insulin, BMI, "
        "diabetes pedigree function, age and whether diabetes was diagnosed."
    ),
    expected_insights=(
        ExpectedInsight(
            name="glucose_by_outcome",
            variables=("Outcome", "Glucose"),
            acceptable_charts=("box", "bar"),
            rationale=(
                "Plasma glucose from the oral glucose tolerance test is much "
                "higher for women who developed diabetes; diabetes is "
                "diagnosed by that test, so it is the strongest single "
                "predictor."
            ),
        ),
        ExpectedInsight(
            name="bmi_by_outcome",
            variables=("Outcome", "BMI"),
            acceptable_charts=("box", "bar"),
            rationale=(
                "Women who developed diabetes have a higher BMI, a "
                "well-established risk factor."
            ),
        ),
        ExpectedInsight(
            name="age_by_outcome",
            variables=("Outcome", "Age"),
            acceptable_charts=("box", "bar"),
            rationale=(
                "Women who developed diabetes are older on average, another "
                "established risk factor."
            ),
        ),
        ExpectedInsight(
            name="insulin_zero_values",
            variables=("Insulin",),
            acceptable_charts=("histogram",),
            required_x="Insulin",
            rationale=(
                "Insulin is 0 for nearly half the rows, which is "
                "physiologically impossible: missing values coded as zero, "
                "although the original documentation listed no missing "
                "values. This is the best-known data-quality trap in the "
                "dataset."
            ),
        ),
    ),
    expected_semantics=(
        ExpectedSemanticType(
            column="Pregnancies",
            acceptable_types=("numeric_discrete", "numeric_continuous"),
            rationale="Number of pregnancies, a count.",
        ),
        ExpectedSemanticType(
            column="Glucose",
            acceptable_types=("numeric_continuous", "numeric_discrete"),
            rationale="Plasma glucose in mg/dl, recorded as whole numbers.",
        ),
        ExpectedSemanticType(
            column="BloodPressure",
            acceptable_types=("numeric_continuous", "numeric_discrete"),
            rationale="Diastolic blood pressure in mm Hg, whole numbers.",
        ),
        ExpectedSemanticType(
            column="SkinThickness",
            acceptable_types=("numeric_continuous", "numeric_discrete"),
            rationale="Triceps skin fold thickness in mm, whole numbers.",
        ),
        ExpectedSemanticType(
            column="Insulin",
            acceptable_types=("numeric_continuous", "numeric_discrete"),
            rationale="Two-hour serum insulin in mu U/ml, whole numbers.",
        ),
        ExpectedSemanticType(
            column="BMI",
            acceptable_types=("numeric_continuous",),
            rationale="Body mass index.",
        ),
        ExpectedSemanticType(
            column="DiabetesPedigreeFunction",
            acceptable_types=("numeric_continuous",),
            rationale="A score of family history of diabetes.",
        ),
        ExpectedSemanticType(
            column="Age",
            acceptable_types=("numeric_continuous", "numeric_discrete"),
            rationale="Age in years.",
        ),
        ExpectedSemanticType(
            column="Outcome",
            acceptable_types=("boolean",),
            rationale="Whether diabetes was diagnosed, as 1 or 0.",
        ),
    ),
    preprocessing_notes=(
        "The file is used exactly as distributed, zeros included: treating "
        "them is part of what an analyst has to notice."
    ),
)


# ==================================================
# SUITE
# ==================================================

HOLDOUT_DATASETS = (TIPS, DIAMONDS, AUTO_MPG, PIMA)


def build_holdout_suite():
    """
    Return the held-out real-world datasets.

    Like build_real_world_suite(), but for data that no scoring change has
    been developed on. Use it to check a change, never to tune one.
    """

    return list(HOLDOUT_DATASETS)
