# Chart rating packet

## Instructions

You rate each chart on three separate scales.

VALIDITY: is the relationship shown real? Pick the FIRST that applies.
  1. artifact: the pattern comes from how the file was built or coded. Also give the cause: "row order" (a row number or the order of rows), "missing code" (a value standing for missing, such as 0 or 'unknown'), "after outcome" (a column recorded after the outcome), "units" (a unit mix-up) or "other".
  2. no visible relationship: no relationship is visible (for two time series: not in the raw panel and not in the detrended panel).
  3. shared trend only: ONLY for two time series shown with two panels. The raw panel shows a relationship but the detrended panel (time trend, season and time of day removed) does not.
  4. real relationship: a relationship is visible (for two time series: it is still visible after detrending). One series plotted against time or a calendar field (season, month, hour) with a consistent trend or cycle is real: a temporal trend.

NOVELTY (only if validity is "real relationship"; otherwise leave blank): would a typical analyst expect it?
  1 = implied by definition, units, accounting or construction (e.g. minimum vs maximum price, carat vs length, a cumulative count vs age, a column defined from the other).
  2 = expected from common domain knowledge (e.g. heavier cars use more fuel; it is warmer in summer).
  3 = not obvious; a reader would probably learn something.

USEFULNESS (always): for someone exploring this dataset for the first time, with no outcome chosen, is this chart worth one of the top 5 slots?
  1 = not worth a slot; 2 = worth seeing; 3 = belongs near the top.

ALSO, per item: is any information missing that you need to judge it (yes/no, and what)? Could you read the chart (yes/no)? Mark unsure = 1 if you hesitated on any scale.

Some items in this packet are decoys made from shuffled data. Rate every item the same way; at the end you will be asked which items you suspect are decoys.

## Datasets

### Bike Sharing: daily Capital Bikeshare rentals and weather, Washington DC, 2011 to 2012
- One row: One day of Capital Bikeshare (Washington, DC) rentals.
- Period: 1 January 2011 to 31 December 2012, 731 days.
- Row order: Rows are in date order, one per day.
- Selection: Every day in the period. Weather columns come from a separate weather source joined by date (UCI readme, not re-fetched).
- Recorded after an outcome: None. The rental count cnt is the sum of casual and registered rentals; those two columns were removed for the benchmark.

### NYC Weather 2013: hourly weather at three New York airports
- One row: One hourly weather observation at one of three New York airports (EWR, JFK, LGA).
- Period: 1 January to 30 December 2013 (UTC), about 8,700 hours per airport.
- Row order: Rows are grouped by airport, then in time order within each airport. Each airport is its own hourly time series.
- Selection: Automated ASOS station reports (Iowa Environmental Mesonet). Some hours are missing; wind gust is recorded only when gusts occur.
- Recorded after an outcome: Not applicable.

### Diamonds: price and attributes of about 54,000 round-cut diamonds
- One row: One round-cut diamond.
- Period: Not documented.
- Row order: Rows are sorted by price, then other columns; the order carries no time information.
- Selection: Not documented beyond 'almost 54,000 diamonds'.
- Recorded after an outcome: Not applicable.

### Cars93: 93 car models on sale in the USA in 1993
- One row: One 1993 passenger car model on sale in the USA.
- Period: Model year 1993.
- Row order: Alphabetical by manufacturer and model; no time information.
- Selection: Chosen at random from 1993 models listed in both Consumer Reports and the PACE Buying Guide; pickups and SUVs excluded; duplicate badge-engineered models listed once.
- Recorded after an outcome: Not applicable.

## Practice (reference answers given)

### Practice 1
Chart: practice_1.png
Dataset: Exercise: pulse of 30 people at three times, by diet and kind of exercise (One pulse reading for one person at one time point. Not documented.)
Unnamed: 0: Column written by pandas when the table was saved: the original row index.
pulse: Pulse, beats per minute.
n = 90. Spearman rho = 0.709 (95% interval 0.575 to 0.792)
Reference: validity = artifact; novelty = blank; usefulness = 1. x is the saved row index; it tracks pulse only because rows are sorted by kind of exercise.

### Practice 2
Chart: practice_2.png
Dataset: Flights: monthly airline passengers, 1949 to 1960 (One month of airline passengers. 1949 to 1960.)
date: Month.
passengers: Airline passengers that month, thousands.
n = 144. Spearman rho = 0.952 (95% interval 0.930 to 0.963)
Reference: validity = real relationship; novelty = 2; usefulness = 3. A temporal trend with a yearly cycle: real. Growth in air travel is expected, so novelty 2.

### Practice 3
Chart: practice_3.png
Dataset: Health expenditure: six OECD countries, 1970 to 2020 (One country in one year. 1970 to 2020.)
Spending_USD: Health spending per person, US dollars (nominal).
Life_Expectancy: Life expectancy at birth, years.
n = 51. Spearman rho = 0.978 (95% interval 0.921 to 0.998); after detrending: Spearman rho = -0.044
Right panel: each series minus its 5-year trend.
Reference: validity = shared trend only; novelty = blank; usefulness = 1. Both series rise over the years. After the 5-year trend is removed, rho = -0.04: the link is gone, so it is a shared trend only.

### Practice 4
Chart: practice_4.png
Dataset: Auto MPG: car models, 1970 to 1982 (One car model. Model years 1970 to 1982.)
cylinders: Number of cylinders.
displacement: Engine displacement, cubic inches.
n = 398. Spearman rho = 0.912 (95% interval 0.891 to 0.926)
Reference: validity = real relationship; novelty = 1; usefulness = 1. Displacement is the cylinders' combined volume, so more cylinders means more displacement by construction: novelty 1.

## Items

### 1. Item CJ14
Chart: item_CJ14.png
Dataset: NYC Weather 2013: hourly weather at three New York airports
time_hour: Date and hour of the observation.
dewp: Dew point, °F: the temperature at which the air would be saturated.
n = 26,114. Spearman rho = 0.248 (95% interval 0.235 to 0.263)

### 2. Item JS45
Chart: item_JS45.png
Dataset: Diamonds: price and attributes of about 54,000 round-cut diamonds
cut: Cut quality: Fair, Good, Very Good, Premium, Ideal.
table: Width of the top of the diamond relative to its widest point, percent.
n = 53,940. Kruskal-Wallis epsilon-squared (share of rank variance explained by the groups) = 0.384 (95% interval 0.377 to 0.389)

### 3. Item NL45
Chart: item_NL45.png
Dataset: Bike Sharing: daily Capital Bikeshare rentals and weather, Washington DC, 2011 to 2012
windspeed: Wind speed, divided by 67.
cnt: Total bike rentals that day (casual plus registered).
n = 731. Spearman rho = -0.217 (95% interval -0.278 to -0.150); after detrending: Spearman rho = -0.183
Right panel: each series minus its month-long trend.

### 4. Item CK73
Chart: item_CK73.png
Dataset: Cars93: 93 car models on sale in the USA in 1993
Price: Midrange price, $1,000: defined as the average of Min.Price and Max.Price.
MPG.city: City fuel economy, miles per US gallon (EPA).
n = 93. Spearman rho = -0.786 (95% interval -0.850 to -0.700)

### 5. Item KS50
Chart: item_KS50.png
Dataset: Bike Sharing: daily Capital Bikeshare rentals and weather, Washington DC, 2011 to 2012
season: Season code 1 to 4 (the readme labels 1 as spring, but 1 January falls in season 1, so 1 is roughly winter).
temp: Temperature in Celsius, normalised: divided by 41 (the readme's maximum).
n = 731. Kruskal-Wallis epsilon-squared (share of rank variance explained by the groups) = 0.689 (95% interval 0.650 to 0.725)

### 6. Item TU66
Chart: item_TU66.png
Dataset: NYC Weather 2013: hourly weather at three New York airports
time_hour: Date and hour of the observation.
temp: Temperature, °F.
n = 26,114. Spearman rho = 0.262 (95% interval 0.247 to 0.277)

### 7. Item ZH71
Chart: item_ZH71.png
Dataset: Cars93: 93 car models on sale in the USA in 1993
Price: Midrange price, $1,000: defined as the average of Min.Price and Max.Price.
Fuel.tank.capacity: Fuel tank capacity, US gallons.
n = 93. Spearman rho = 0.791 (95% interval 0.684 to 0.863)

### 8. Item NT37
Chart: item_NT37.png
Dataset: Cars93: 93 car models on sale in the USA in 1993
Manufacturer: Manufacturer.
Price: Midrange price, $1,000: defined as the average of Min.Price and Max.Price.
n = 93. Kruskal-Wallis epsilon-squared (share of rank variance explained by the groups) = 0.297 (95% interval not shown: unreliable with many small groups)

### 9. Item UQ43
Chart: item_UQ43.png
Dataset: Diamonds: price and attributes of about 54,000 round-cut diamonds
carat: Weight, carats.
z: Depth, mm. A value of 0 marks a missing measurement.
n = 53,940. Spearman rho = 0.993 (95% interval 0.992 to 0.994)

### 10. Item VB21
Chart: item_VB21.png
Dataset: Bike Sharing: daily Capital Bikeshare rentals and weather, Washington DC, 2011 to 2012
temp: Temperature in Celsius, normalised: divided by 41 (the readme's maximum).
atemp: 'Feels-like' temperature in Celsius, normalised: divided by 50. Computed from temperature, humidity and wind.
n = 731. Spearman rho = 0.993 (95% interval 0.981 to 0.998); after detrending: Spearman rho = 0.973
Right panel: each series minus its month-long trend.

### 11. Item CD63
Chart: item_CD63.png
Dataset: NYC Weather 2013: hourly weather at three New York airports
precip: Precipitation that hour, inches.
visib: Visibility, miles (reports cap at 10).
n = 26,115. Spearman rho = -0.467 (95% interval -0.483 to -0.452); after detrending: Spearman rho = -0.397
Right panel: each series minus its hour-of-day and month-long trend, within each airport.

### 12. Item RL91
Chart: item_RL91.png
Dataset: Bike Sharing: daily Capital Bikeshare rentals and weather, Washington DC, 2011 to 2012
weathersit: Weather type: 1 clear or partly cloudy, 2 mist or cloudy, 3 light rain or snow, 4 heavy rain or snow.
hum: Relative humidity, divided by 100.
n = 731. Kruskal-Wallis epsilon-squared (share of rank variance explained by the groups) = 0.356 (95% interval 0.297 to 0.414)

### 13. Item TG75
Chart: item_TG75.png
Dataset: Diamonds: price and attributes of about 54,000 round-cut diamonds
cut: Cut quality: Fair, Good, Very Good, Premium, Ideal.
depth: Total depth percentage, defined as 2 × z / (x + y).
n = 53,940. Kruskal-Wallis epsilon-squared (share of rank variance explained by the groups) = 0.107 (95% interval 0.101 to 0.114)

### 14. Item SG23
Chart: item_SG23.png
Dataset: Bike Sharing: daily Capital Bikeshare rentals and weather, Washington DC, 2011 to 2012
atemp: 'Feels-like' temperature in Celsius, normalised: divided by 50. Computed from temperature, humidity and wind.
cnt: Total bike rentals that day (casual plus registered).
n = 731. Spearman rho = 0.623 (95% interval 0.576 to 0.665); after detrending: Spearman rho = 0.238
Right panel: each series minus its month-long trend.

### 15. Item WL81
Chart: item_WL81.png
Dataset: NYC Weather 2013: hourly weather at three New York airports
temp: Temperature, °F.
pressure: Sea-level pressure, millibars.
n = 23,386. Spearman rho = -0.240 (95% interval -0.252 to -0.229); after detrending: Spearman rho = -0.281
Right panel: each series minus its hour-of-day and month-long trend, within each airport.

### 16. Item JX16
Chart: item_JX16.png
Dataset: Cars93: 93 car models on sale in the USA in 1993
MPG.city: City fuel economy, miles per US gallon (EPA).
MPG.highway: Highway fuel economy, miles per US gallon (EPA).
n = 93. Spearman rho = 0.936 (95% interval 0.899 to 0.956)

### 17. Item NF54
Chart: item_NF54.png
Dataset: Bike Sharing: daily Capital Bikeshare rentals and weather, Washington DC, 2011 to 2012
season: Season code 1 to 4 (the readme labels 1 as spring, but 1 January falls in season 1, so 1 is roughly winter).
atemp: 'Feels-like' temperature in Celsius, normalised: divided by 50. Computed from temperature, humidity and wind.
n = 731. Kruskal-Wallis epsilon-squared (share of rank variance explained by the groups) = 0.678 (95% interval 0.639 to 0.715)

### 18. Item QJ42
Chart: item_QJ42.png
Dataset: Diamonds: price and attributes of about 54,000 round-cut diamonds
clarity: Clarity: I1 (worst), SI2, SI1, VS2, VS1, VVS2, VVS1, IF (best).
depth: Total depth percentage, defined as 2 × z / (x + y).
n = 53,940. Kruskal-Wallis epsilon-squared (share of rank variance explained by the groups) = 0.008 (95% interval 0.007 to 0.010)

### 19. Item YB19
Chart: item_YB19.png
Dataset: NYC Weather 2013: hourly weather at three New York airports
humid: Relative humidity, percent. Computed from temperature and dew point.
visib: Visibility, miles (reports cap at 10).
n = 26,114. Spearman rho = -0.547 (95% interval -0.555 to -0.538); after detrending: Spearman rho = -0.441
Right panel: each series minus its hour-of-day and month-long trend, within each airport.

### 20. Item YR29
Chart: item_YR29.png
Dataset: Cars93: 93 car models on sale in the USA in 1993
Origin: USA or non-USA company.
Weight: Weight, pounds.
n = 93. Kruskal-Wallis epsilon-squared (share of rank variance explained by the groups) = 0.000 (95% interval 0.000 to 0.069)

### 21. Item VK47
Chart: item_VK47.png
Dataset: Diamonds: price and attributes of about 54,000 round-cut diamonds
price: Price, US dollars.
z: Depth, mm. A value of 0 marks a missing measurement.
n = 53,940. Spearman rho = 0.957 (95% interval 0.956 to 0.958)

### 22. Item QM83
Chart: item_QM83.png
Dataset: Diamonds: price and attributes of about 54,000 round-cut diamonds
clarity: Clarity: I1 (worst), SI2, SI1, VS2, VS1, VVS2, VVS1, IF (best).
price: Price, US dollars.
n = 53,940. Kruskal-Wallis epsilon-squared (share of rank variance explained by the groups) = 0.050 (95% interval 0.047 to 0.054)

### 23. Item ZY46
Chart: item_ZY46.png
Dataset: NYC Weather 2013: hourly weather at three New York airports
wind_speed: Wind speed, mph.
wind_gust: Wind gust speed, mph. Recorded only when gusts occur; blank otherwise.
n = 5,337. Spearman rho = 0.874 (95% interval 0.866 to 0.882); after detrending: Spearman rho = 0.850
Right panel: each series minus its hour-of-day and month-long trend, within each airport.

### 24. Item QP92
Chart: item_QP92.png
Dataset: Cars93: 93 car models on sale in the USA in 1993
Type: Type: Small, Sporty, Compact, Midsize, Large, Van.
Price: Midrange price, $1,000: defined as the average of Min.Price and Max.Price.
n = 93. Kruskal-Wallis epsilon-squared (share of rank variance explained by the groups) = 0.536 (95% interval 0.416 to 0.690)

### 25. Item WJ54
Chart: item_WJ54.png
Dataset: Cars93: 93 car models on sale in the USA in 1993
Min.Price: Price of a basic version, $1,000.
Price: Midrange price, $1,000: defined as the average of Min.Price and Max.Price.
n = 93. Spearman rho = 0.974 (95% interval 0.950 to 0.982)

### 26. Item PF19
Chart: item_PF19.png
Dataset: NYC Weather 2013: hourly weather at three New York airports
humid: Relative humidity, percent. Computed from temperature and dew point.
wind_speed: Wind speed, mph.
n = 26,110. Spearman rho = -0.124 (95% interval -0.135 to -0.112); after detrending: Spearman rho = -0.015
Right panel: each series minus its hour-of-day and month-long trend, within each airport.

### 27. Item NZ92
Chart: item_NZ92.png
Dataset: Diamonds: price and attributes of about 54,000 round-cut diamonds
price: Price, US dollars.
y: Width, mm. A value of 0 marks a missing measurement.
n = 53,940. Spearman rho = 0.963 (95% interval 0.962 to 0.964)

### 28. Item HP71
Chart: item_HP71.png
Dataset: Bike Sharing: daily Capital Bikeshare rentals and weather, Washington DC, 2011 to 2012
atemp: 'Feels-like' temperature in Celsius, normalised: divided by 50. Computed from temperature, humidity and wind.
windspeed: Wind speed, divided by 67.
n = 731. Spearman rho = -0.149 (95% interval -0.224 to -0.079); after detrending: Spearman rho = -0.028
Right panel: each series minus its month-long trend.

### 29. Item JH40
Chart: item_JH40.png
Dataset: NYC Weather 2013: hourly weather at three New York airports
temp: Temperature, °F.
wind_gust: Wind gust speed, mph. Recorded only when gusts occur; blank otherwise.
n = 5,337. Spearman rho = -0.321 (95% interval -0.346 to -0.297); after detrending: Spearman rho = -0.139
Right panel: each series minus its hour-of-day and month-long trend, within each airport.

### 30. Item BX30
Chart: item_BX30.png
Dataset: NYC Weather 2013: hourly weather at three New York airports
temp: Temperature, °F.
wind_dir: Wind direction, degrees. 0 is reported when the wind is calm (speed 0), meaning no direction.
n = 25,654. Spearman rho = -0.174 (95% interval -0.187 to -0.163); after detrending: Spearman rho = -0.099
Right panel: each series minus its hour-of-day and month-long trend, within each airport.

### 31. Item JP64
Chart: item_JP64.png
Dataset: Diamonds: price and attributes of about 54,000 round-cut diamonds
table: Width of the top of the diamond relative to its widest point, percent.
price: Price, US dollars.
n = 53,940. Spearman rho = 0.172 (95% interval 0.163 to 0.179)

### 32. Item CW92
Chart: item_CW92.png
Dataset: Bike Sharing: daily Capital Bikeshare rentals and weather, Washington DC, 2011 to 2012
weekday: Day of week, 0 = Sunday to 6 = Saturday.
hum: Relative humidity, divided by 100.
n = 731. Kruskal-Wallis epsilon-squared (share of rank variance explained by the groups) = 0.000 (95% interval 0.000 to 0.021)

### 33. Item QV82
Chart: item_QV82.png
Dataset: Cars93: 93 car models on sale in the USA in 1993
EngineSize: Engine size, litres.
Weight: Weight, pounds.
n = 93. Spearman rho = 0.898 (95% interval 0.820 to 0.936)

### 34. Item NX18
Chart: item_NX18.png
Dataset: Cars93: 93 car models on sale in the USA in 1993
Fuel.tank.capacity: Fuel tank capacity, US gallons.
Weight: Weight, pounds.
n = 93. Spearman rho = 0.894 (95% interval 0.822 to 0.935)

### 35. Item BF43
Chart: item_BF43.png
Dataset: Bike Sharing: daily Capital Bikeshare rentals and weather, Washington DC, 2011 to 2012
season: Season code 1 to 4 (the readme labels 1 as spring, but 1 January falls in season 1, so 1 is roughly winter).
cnt: Total bike rentals that day (casual plus registered).
n = 731. Kruskal-Wallis epsilon-squared (share of rank variance explained by the groups) = 0.341 (95% interval 0.289 to 0.402)

### 36. Item YF72
Chart: item_YF72.png
Dataset: Bike Sharing: daily Capital Bikeshare rentals and weather, Washington DC, 2011 to 2012
weekday: Day of week, 0 = Sunday to 6 = Saturday.
workingday: 1 if the day is neither a weekend nor a holiday, else 0. Defined from weekday and holiday.
n = 731. Kruskal-Wallis epsilon-squared (share of rank variance explained by the groups) = 0.880 (95% interval 0.834 to 0.925)

### 37. Item UR72
Chart: item_UR72.png
Dataset: Cars93: 93 car models on sale in the USA in 1993
Manufacturer: Manufacturer.
Price: Midrange price, $1,000: defined as the average of Min.Price and Max.Price.
n = 93. Kruskal-Wallis epsilon-squared (share of rank variance explained by the groups) = 0.297 (95% interval not shown: unreliable with many small groups)

### 38. Item WZ25
Chart: item_WZ25.png
Dataset: Diamonds: price and attributes of about 54,000 round-cut diamonds
carat: Weight, carats.
y: Width, mm. A value of 0 marks a missing measurement.
n = 53,940. Spearman rho = 0.996 (95% interval 0.995 to 0.996)

### 39. Item FC16
Chart: item_FC16.png
Dataset: Bike Sharing: daily Capital Bikeshare rentals and weather, Washington DC, 2011 to 2012
temp: Temperature in Celsius, normalised: divided by 41 (the readme's maximum).
windspeed: Wind speed, divided by 67.
n = 731. Spearman rho = -0.168 (95% interval -0.229 to -0.099); after detrending: Spearman rho = -0.002
Right panel: each series minus its month-long trend.

### 40. Item XT62
Chart: item_XT62.png
Dataset: NYC Weather 2013: hourly weather at three New York airports
temp: Temperature, °F.
humid: Relative humidity, percent. Computed from temperature and dew point.
n = 26,114. Spearman rho = 0.097 (95% interval 0.085 to 0.106); after detrending: Spearman rho = 0.180
Right panel: each series minus its hour-of-day and month-long trend, within each airport.

### 41. Item GT25
Chart: item_GT25.png
Dataset: Bike Sharing: daily Capital Bikeshare rentals and weather, Washington DC, 2011 to 2012
temp: Temperature in Celsius, normalised: divided by 41 (the readme's maximum).
cnt: Total bike rentals that day (casual plus registered).
n = 731. Spearman rho = 0.622 (95% interval 0.577 to 0.663); after detrending: Spearman rho = 0.219
Right panel: each series minus its month-long trend.

### 42. Item HG42
Chart: item_HG42.png
Dataset: Diamonds: price and attributes of about 54,000 round-cut diamonds
carat: Weight, carats.
price: Price, US dollars.
n = 53,940. Spearman rho = 0.963 (95% interval 0.962 to 0.964)

### 43. Item SK63
Chart: item_SK63.png
Dataset: Cars93: 93 car models on sale in the USA in 1993
Price: Midrange price, $1,000: defined as the average of Min.Price and Max.Price.
Weight: Weight, pounds.
n = 93. Spearman rho = 0.781 (95% interval 0.669 to 0.866)

### 44. Item XV61
Chart: item_XV61.png
Dataset: Cars93: 93 car models on sale in the USA in 1993
Price: Midrange price, $1,000: defined as the average of Min.Price and Max.Price.
EngineSize: Engine size, litres.
n = 93. Spearman rho = 0.727 (95% interval 0.568 to 0.834)

### 45. Item FP83
Chart: item_FP83.png
Dataset: Cars93: 93 car models on sale in the USA in 1993
MPG.highway: Highway fuel economy, miles per US gallon (EPA).
Rev.per.mile: 
n = 93. Spearman rho = -0.229 (95% interval -0.394 to -0.009)

### 46. Item YB62
Chart: item_YB62.png
Dataset: NYC Weather 2013: hourly weather at three New York airports
time_hour: Date and hour of the observation.
hour: Hour of the day, 0 to 23 (local time).
n = 26,115. Spearman rho = -0.001 (95% interval -0.013 to 0.011)

### 47. Item WV84
Chart: item_WV84.png
Dataset: Cars93: 93 car models on sale in the USA in 1993
MPG.highway: Highway fuel economy, miles per US gallon (EPA).
Weight: Weight, pounds.
n = 93. Spearman rho = -0.233 (95% interval -0.415 to -0.021)

### 48. Item XY75
Chart: item_XY75.png
Dataset: Diamonds: price and attributes of about 54,000 round-cut diamonds
cut: Cut quality: Fair, Good, Very Good, Premium, Ideal.
price: Price, US dollars.
n = 53,940. Kruskal-Wallis epsilon-squared (share of rank variance explained by the groups) = 0.018 (95% interval 0.016 to 0.020)

### 49. Item CX51
Chart: item_CX51.png
Dataset: Cars93: 93 car models on sale in the USA in 1993
Type: Type: Small, Sporty, Compact, Midsize, Large, Van.
Wheelbase: Wheelbase, inches.
n = 93. Kruskal-Wallis epsilon-squared (share of rank variance explained by the groups) = 0.839 (95% interval 0.785 to 0.883)

### 50. Item EQ80
Chart: item_EQ80.png
Dataset: Diamonds: price and attributes of about 54,000 round-cut diamonds
carat: Weight, carats.
x: Length, mm. A value of 0 marks a missing measurement.
n = 53,940. Spearman rho = 0.996 (95% interval 0.996 to 0.997)

### 51. Item HU57
Chart: item_HU57.png
Dataset: Diamonds: price and attributes of about 54,000 round-cut diamonds
price: Price, US dollars.
x: Length, mm. A value of 0 marks a missing measurement.
n = 53,940. Spearman rho = 0.963 (95% interval 0.962 to 0.964)

### 52. Item SQ93
Chart: item_SQ93.png
Dataset: NYC Weather 2013: hourly weather at three New York airports
dewp: Dew point, °F: the temperature at which the air would be saturated.
humid: Relative humidity, percent. Computed from temperature and dew point.
n = 26,114. Spearman rho = 0.510 (95% interval 0.502 to 0.518); after detrending: Spearman rho = 0.819
Right panel: each series minus its hour-of-day and month-long trend, within each airport.

### 53. Item ZR25
Chart: item_ZR25.png
Dataset: Diamonds: price and attributes of about 54,000 round-cut diamonds
x: Length, mm. A value of 0 marks a missing measurement.
y: Width, mm. A value of 0 marks a missing measurement.
n = 53,940. Spearman rho = 0.998 (95% interval 0.998 to 0.998)

### 54. Item QX31
Chart: item_QX31.png
Dataset: Diamonds: price and attributes of about 54,000 round-cut diamonds
x: Length, mm. A value of 0 marks a missing measurement.
z: Depth, mm. A value of 0 marks a missing measurement.
n = 53,940. Spearman rho = 0.987 (95% interval 0.987 to 0.988)

### 55. Item UA41
Chart: item_UA41.png
Dataset: Cars93: 93 car models on sale in the USA in 1993
Weight: Weight, pounds.
MPG.city: City fuel economy, miles per US gallon (EPA).
n = 93. Spearman rho = -0.893 (95% interval -0.934 to -0.829)

### 56. Item MN93
Chart: item_MN93.png
Dataset: NYC Weather 2013: hourly weather at three New York airports
temp: Temperature, °F.
dewp: Dew point, °F: the temperature at which the air would be saturated.
n = 26,114. Spearman rho = 0.895 (95% interval 0.893 to 0.898); after detrending: Spearman rho = 0.669
Right panel: each series minus its hour-of-day and month-long trend, within each airport.

### 57. Item LQ61
Chart: item_LQ61.png
Dataset: Bike Sharing: daily Capital Bikeshare rentals and weather, Washington DC, 2011 to 2012
season: Season code 1 to 4 (the readme labels 1 as spring, but 1 January falls in season 1, so 1 is roughly winter).
temp: Temperature in Celsius, normalised: divided by 41 (the readme's maximum).
n = 731. Kruskal-Wallis epsilon-squared (share of rank variance explained by the groups) = 0.689 (95% interval 0.656 to 0.724)

### 58. Item NX91
Chart: item_NX91.png
Dataset: Diamonds: price and attributes of about 54,000 round-cut diamonds
depth: Total depth percentage, defined as 2 × z / (x + y).
y: Width, mm. A value of 0 marks a missing measurement.
n = 53,940. Spearman rho = 0.007 (95% interval -0.002 to 0.015)

### 59. Item KT27
Chart: item_KT27.png
Dataset: NYC Weather 2013: hourly weather at three New York airports
dewp: Dew point, °F: the temperature at which the air would be saturated.
wind_gust: Wind gust speed, mph. Recorded only when gusts occur; blank otherwise.
n = 5,337. Spearman rho = -0.206 (95% interval -0.232 to -0.179); after detrending: Spearman rho = -0.046
Right panel: each series minus its hour-of-day and month-long trend, within each airport.

### 60. Item WL34
Chart: item_WL34.png
Dataset: Cars93: 93 car models on sale in the USA in 1993
Price: Midrange price, $1,000: defined as the average of Min.Price and Max.Price.
Max.Price: Price of a premium version, $1,000.
n = 93. Spearman rho = 0.984 (95% interval 0.969 to 0.989)

### 61. Item LK26
Chart: item_LK26.png
Dataset: Cars93: 93 car models on sale in the USA in 1993
Min.Price: Price of a basic version, $1,000.
Max.Price: Price of a premium version, $1,000.
n = 93. Spearman rho = 0.923 (95% interval 0.882 to 0.949)

### 62. Item RN72
Chart: item_RN72.png
Dataset: Bike Sharing: daily Capital Bikeshare rentals and weather, Washington DC, 2011 to 2012
dteday: Date.
temp: Temperature in Celsius, normalised: divided by 41 (the readme's maximum).
n = 731. Spearman rho = 0.142 (95% interval 0.065 to 0.228)

### 63. Item WJ44
Chart: item_WJ44.png
Dataset: NYC Weather 2013: hourly weather at three New York airports
wind_dir: Wind direction, degrees. 0 is reported when the wind is calm (speed 0), meaning no direction.
visib: Visibility, miles (reports cap at 10).
n = 25,655. Spearman rho = -0.019 (95% interval -0.031 to -0.007); after detrending: Spearman rho = 0.002
Right panel: each series minus its hour-of-day and month-long trend, within each airport.
