# Discovery-labelling pilot: rating packet

## Rubric

Label each chart with the FIRST of these that applies:

1. Artifact: the pattern comes from how the file was built or coded, not from the thing measured. Examples: a row number, a missing-value code, a column recorded after the outcome, a unit mix-up.
2. No real relationship: the chart shows no relationship a reader would act on.
3. Valid but trivial: the relationship is true by definition, by units or by physics (for example city vs highway MPG, carat vs the x dimension, minimum vs maximum price).
4. Valid finding: none of the above; the relationship is real and not implied by how the columns are defined.

Tick "unsure" if you hesitated, and give a one-line reason whenever you can. Judge from the chart, the column descriptions, n and the effect size. You are not told which system produced a chart, where it ranked, or how it was scored.

## Practice (reference labels given)

### Practice 1
Chart: practice_1.png
Dataset: Iris: 150 iris flowers of three species
petal_length: Petal length, cm.
petal_width: Petal width, cm.
n = 150. Spearman ρ = 0.938 (95% interval 0.916 to 0.952)
Reference label: valid finding. Longer petals are wider, and the three species form separate clusters; nothing in the definitions forces it.

### Practice 2
Chart: practice_2.png
Dataset: Exercise: pulse of 30 people at three times, by diet and kind of exercise
Unnamed: 0: Column written by pandas when the table was saved: the original row index.
pulse: Pulse, beats per minute, measured after the exercise.
n = 90. Spearman ρ = 0.709 (95% interval 0.585 to 0.796)
Reference label: artifact. The x column is the saved row index; it tracks pulse only because rows are sorted by kind of exercise.

### Practice 3
Chart: practice_3.png
Dataset: Auto MPG: 398 car models, 1970 to 1982
weight: Car weight, pounds.
mpg: Fuel economy, miles per US gallon.
n = 398. Spearman ρ = -0.875 (95% interval -0.897 to -0.847)
Reference label: valid finding. Heavier cars use more fuel. Physics makes it plausible but does not make it true by definition, so it is a finding, not trivial.

## Items

### 1. Item GG79
Chart: item_GG79.png
Dataset: Bank Marketing: 45,211 clients called in a Portuguese bank's term-deposit campaign
pdays: Days since the client was last contacted in a previous campaign; -1 means the client was not contacted before.
previous: Number of contacts with this client before this campaign.
n = 45,211. Spearman ρ = 0.986 (95% interval 0.985 to 0.986)

### 2. Item PX68
Chart: item_PX68.png
Dataset: US Economics: monthly US economic series, 1967 to 2015 (FRED, via ggplot2)
pce: Personal consumption expenditures, billions of US dollars (not adjusted for inflation).
psavert: Personal savings rate, percent of disposable income.
n = 574. Spearman ρ = -0.841 (95% interval -0.908 to -0.719)

### 3. Item VZ19
Chart: item_VZ19.png
Dataset: Bank Marketing: 45,211 clients called in a Portuguese bank's term-deposit campaign
age: Client's age, years.
previous: Number of contacts with this client before this campaign.
n = 45,211. Spearman ρ = 0.002 (95% interval -0.007 to 0.012)

### 4. Item LM81
Chart: item_LM81.png
Dataset: US Economics: monthly US economic series, 1967 to 2015 (FRED, via ggplot2)
date: Month of the observation (monthly, July 1967 to April 2015).
unemploy: Number of unemployed people, thousands.
n = 574. Spearman ρ = 0.595 (95% interval 0.294 to 0.773)

### 5. Item PH11
Chart: item_PH11.png
Dataset: Bank Marketing: 45,211 clients called in a Portuguese bank's term-deposit campaign
education: Education level. 'unknown' marks a missing value.
y: Whether the client subscribed to a term deposit (the campaign's goal).
n = 45,211. Kruskal–Wallis ε² (share of rank variance explained by the groups) = 0.005 (95% interval 0.004 to 0.007)

### 6. Item TY52
Chart: item_TY52.png
Dataset: Bank Marketing: 45,211 clients called in a Portuguese bank's term-deposit campaign
default: Whether the client has credit in default.
balance: Average yearly account balance, euros.
n = 45,211. Kruskal–Wallis ε² (share of rank variance explained by the groups) = 0.028 (95% interval 0.026 to 0.031)

### 7. Item HP93
Chart: item_HP93.png
Dataset: US Economics: monthly US economic series, 1967 to 2015 (FRED, via ggplot2)
pce: Personal consumption expenditures, billions of US dollars (not adjusted for inflation).
pop: Total US population, thousands.
n = 574. Spearman ρ = 1.000 (95% interval 0.998 to 1.000)

### 8. Item GD71
Chart: item_GD71.png
Dataset: Bank Marketing: 45,211 clients called in a Portuguese bank's term-deposit campaign
contact: How the client was contacted (cellular, telephone). 'unknown' marks a missing value.
y: Whether the client subscribed to a term deposit (the campaign's goal).
n = 45,211. Kruskal–Wallis ε² (share of rank variance explained by the groups) = 0.023 (95% interval 0.021 to 0.025)

### 9. Item FG10
Chart: item_FG10.png
Dataset: Bank Marketing: 45,211 clients called in a Portuguese bank's term-deposit campaign
housing: Whether the client has a housing loan.
y: Whether the client subscribed to a term deposit (the campaign's goal).
n = 45,211. Kruskal–Wallis ε² (share of rank variance explained by the groups) = 0.019 (95% interval 0.017 to 0.022)

### 10. Item KF87
Chart: item_KF87.png
Dataset: Pima Diabetes: 768 women of Pima heritage aged 21+, medical measurements and diabetes diagnosis
Pregnancies: Number of times pregnant.
DiabetesPedigreeFunction: Diabetes pedigree function: a score summarising diabetes in the woman's relatives.
n = 768. Spearman ρ = -0.071 (95% interval -0.143 to 0.001)

### 11. Item AU12
Chart: item_AU12.png
Dataset: Bank Marketing: 45,211 clients called in a Portuguese bank's term-deposit campaign
poutcome: Outcome of the previous campaign (failure, other, success). 'unknown' marks a missing value, mostly clients not contacted before.
pdays: Days since the client was last contacted in a previous campaign; -1 means the client was not contacted before.
n = 45,211. Kruskal–Wallis ε² (share of rank variance explained by the groups) = 0.987 (95% interval 0.986 to 0.988)

### 12. Item JR91
Chart: item_JR91.png
Dataset: Pima Diabetes: 768 women of Pima heritage aged 21+, medical measurements and diabetes diagnosis
Age: Age, years (all women are 21 or older).
Outcome: 1 if the woman was diagnosed with diabetes (within five years of the exam), else 0.
n = 768. Cramér's V = 0.319 (95% interval 0.260 to 0.383)

### 13. Item WL27
Chart: item_WL27.png
Dataset: Bank Marketing: 45,211 clients called in a Portuguese bank's term-deposit campaign
poutcome: Outcome of the previous campaign (failure, other, success). 'unknown' marks a missing value, mostly clients not contacted before.
previous: Number of contacts with this client before this campaign.
n = 45,211. Kruskal–Wallis ε² (share of rank variance explained by the groups) = 0.987 (95% interval 0.986 to 0.988)

### 14. Item GJ11
Chart: item_GJ11.png
Dataset: Bank Marketing: 45,211 clients called in a Portuguese bank's term-deposit campaign
contact: How the client was contacted (cellular, telephone). 'unknown' marks a missing value.
campaign: Number of contacts with this client during this campaign, including the last one.
n = 45,211. Kruskal–Wallis ε² (share of rank variance explained by the groups) = 0.000 (95% interval 0.000 to 0.000)

### 15. Item BV73
Chart: item_BV73.png
Dataset: Bank Marketing: 45,211 clients called in a Portuguese bank's term-deposit campaign
month: Month of the last contact.
housing: Whether the client has a housing loan.
n = 45,211. Kruskal–Wallis ε² (share of rank variance explained by the groups) = 0.254 (95% interval 0.246 to 0.261)

### 16. Item JS28
Chart: item_JS28.png
Dataset: US Economics: monthly US economic series, 1967 to 2015 (FRED, via ggplot2)
pce: Personal consumption expenditures, billions of US dollars (not adjusted for inflation).
unemploy: Number of unemployed people, thousands.
n = 574. Spearman ρ = 0.593 (95% interval 0.300 to 0.763)

### 17. Item AF62
Chart: item_AF62.png
Dataset: Pima Diabetes: 768 women of Pima heritage aged 21+, medical measurements and diabetes diagnosis
SkinThickness: Triceps skin-fold thickness, mm. A value of 0 marks a missing measurement.
Insulin: Two-hour serum insulin, micro-units per mL. A value of 0 marks a missing measurement.
n = 768. Spearman ρ = 0.541 (95% interval 0.486 to 0.594)

### 18. Item MD23
Chart: item_MD23.png
Dataset: Bank Marketing: 45,211 clients called in a Portuguese bank's term-deposit campaign
job: Type of job. 'unknown' marks a missing value.
housing: Whether the client has a housing loan.
n = 45,211. Kruskal–Wallis ε² (share of rank variance explained by the groups) = 0.079 (95% interval 0.075 to 0.084)

### 19. Item JZ78
Chart: item_JZ78.png
Dataset: Pima Diabetes: 768 women of Pima heritage aged 21+, medical measurements and diabetes diagnosis
Pregnancies: Number of times pregnant.
Age: Age, years (all women are 21 or older).
n = 768. Spearman ρ = 0.607 (95% interval 0.557 to 0.653)

### 20. Item PY85
Chart: item_PY85.png
Dataset: Bank Marketing: 45,211 clients called in a Portuguese bank's term-deposit campaign
y: Whether the client subscribed to a term deposit (the campaign's goal).
balance: Average yearly account balance, euros.
n = 45,211. Kruskal–Wallis ε² (share of rank variance explained by the groups) = 0.010 (95% interval 0.009 to 0.012)

### 21. Item RL89
Chart: item_RL89.png
Dataset: Pima Diabetes: 768 women of Pima heritage aged 21+, medical measurements and diabetes diagnosis
DiabetesPedigreeFunction: Diabetes pedigree function: a score summarising diabetes in the woman's relatives.
Outcome: 1 if the woman was diagnosed with diabetes (within five years of the exam), else 0.
n = 768. Cramér's V = 0.185 (95% interval 0.130 to 0.264)

### 22. Item UY73
Chart: item_UY73.png
Dataset: US Economics: monthly US economic series, 1967 to 2015 (FRED, via ggplot2)
pce: Personal consumption expenditures, billions of US dollars (not adjusted for inflation).
uempmed: Median duration of unemployment, weeks.
n = 574. Spearman ρ = 0.727 (95% interval 0.507 to 0.837)

### 23. Item PY12
Chart: item_PY12.png
Dataset: Bank Marketing: 45,211 clients called in a Portuguese bank's term-deposit campaign
poutcome: Outcome of the previous campaign (failure, other, success). 'unknown' marks a missing value, mostly clients not contacted before.
pdays: Days since the client was last contacted in a previous campaign; -1 means the client was not contacted before.
n = 45,211. Kruskal–Wallis ε² (share of rank variance explained by the groups) = 0.987 (95% interval 0.986 to 0.988)

### 24. Item AD24
Chart: item_AD24.png
Dataset: US Economics: monthly US economic series, 1967 to 2015 (FRED, via ggplot2)
date: Month of the observation (monthly, July 1967 to April 2015).
pce: Personal consumption expenditures, billions of US dollars (not adjusted for inflation).
n = 574. Spearman ρ = 1.000 (95% interval 0.998 to 1.000)

### 25. Item BR20
Chart: item_BR20.png
Dataset: Bank Marketing: 45,211 clients called in a Portuguese bank's term-deposit campaign
default: Whether the client has credit in default.
age: Client's age, years.
n = 45,211. Kruskal–Wallis ε² (share of rank variance explained by the groups) = 0.000 (95% interval 0.000 to 0.000)

### 26. Item TT79
Chart: item_TT79.png
Dataset: US Economics: monthly US economic series, 1967 to 2015 (FRED, via ggplot2)
uempmed: Median duration of unemployment, weeks.
unemploy: Number of unemployed people, thousands.
n = 574. Spearman ρ = 0.852 (95% interval 0.727 to 0.912)

### 27. Item PH94
Chart: item_PH94.png
Dataset: US Economics: monthly US economic series, 1967 to 2015 (FRED, via ggplot2)
psavert: Personal savings rate, percent of disposable income.
unemploy: Number of unemployed people, thousands.
n = 574. Spearman ρ = -0.271 (95% interval -0.505 to 0.029)

### 28. Item JX51
Chart: item_JX51.png
Dataset: Bank Marketing: 45,211 clients called in a Portuguese bank's term-deposit campaign
poutcome: Outcome of the previous campaign (failure, other, success). 'unknown' marks a missing value, mostly clients not contacted before.
previous: Number of contacts with this client before this campaign.
n = 45,211. Kruskal–Wallis ε² (share of rank variance explained by the groups) = 0.987 (95% interval 0.986 to 0.988)

### 29. Item QV70
Chart: item_QV70.png
Dataset: US Economics: monthly US economic series, 1967 to 2015 (FRED, via ggplot2)
pop: Total US population, thousands.
unemploy: Number of unemployed people, thousands.
n = 574. Spearman ρ = 0.595 (95% interval 0.308 to 0.777)

### 30. Item FA33
Chart: item_FA33.png
Dataset: Pima Diabetes: 768 women of Pima heritage aged 21+, medical measurements and diabetes diagnosis
Pregnancies: Number of times pregnant.
Outcome: 1 if the woman was diagnosed with diabetes (within five years of the exam), else 0.
n = 768. Cramér's V = 0.245 (95% interval 0.189 to 0.326)

### 31. Item TM81
Chart: item_TM81.png
Dataset: Pima Diabetes: 768 women of Pima heritage aged 21+, medical measurements and diabetes diagnosis
SkinThickness: Triceps skin-fold thickness, mm. A value of 0 marks a missing measurement.
BMI: Body mass index, kg/m². A value of 0 marks a missing measurement.
n = 768. Spearman ρ = 0.444 (95% interval 0.379 to 0.507)

### 32. Item TG81
Chart: item_TG81.png
Dataset: US Economics: monthly US economic series, 1967 to 2015 (FRED, via ggplot2)
date: Month of the observation (monthly, July 1967 to April 2015).
pop: Total US population, thousands.
n = 574. Spearman ρ = 1.000 (95% interval 1.000 to 1.000)

### 33. Item GN88
Chart: item_GN88.png
Dataset: Pima Diabetes: 768 women of Pima heritage aged 21+, medical measurements and diabetes diagnosis
Outcome: 1 if the woman was diagnosed with diabetes (within five years of the exam), else 0.
BloodPressure: Diastolic blood pressure, mm Hg. A value of 0 marks a missing measurement.
n = 768. Kruskal–Wallis ε² (share of rank variance explained by the groups) = 0.000 (95% interval 0.000 to 0.007)
