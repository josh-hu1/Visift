# Review gallery: new top-5 charts and the charts they displaced

Requirement 10 of the [pre-registration](../../../cyclical_fields_preregistration.md). Each row shows a chart that the rule brings into a top 5 (left) beside the chart it pushed out of that top 5 (right), as Visift renders them. No metric measures whether the new charts are better; this is for a by-eye judgement.

Ranks are from the full recommendation list, today (main d039da0) and with the rule. Bike Sharing without an outcome gains two charts, so it displaces two. Regenerate with `make_gallery.py` and `shoot.js` in this folder.

## 1. Bike Sharing, no outcome

| New: **Mnth by Season** (rank 2, score 89.4; not generated today) | Displaced: **Cnt vs Temp** (rank 4 → 6, score 78.1) |
|---|---|
| ![Mnth by Season](1_new_heatmap_season_mnth.png) | ![Cnt vs Temp](1_displaced_scatter_temp_cnt.png) |
| 35% of rows with Season 4 have Mnth 10, against 8% of all rows (strong association, Cramér's V 0.89). | Higher Temp tends to be associated with higher Cnt (correlation 0.63), and a curve fits the pattern better than a straight line (moderate relationship). |

## 2. Bike Sharing, no outcome

| New: **Average Temp by Mnth** (rank 4, score 85.4; not generated today) | Displaced: **Hum by Weathersit** (rank 5 → 7, score 69.8) |
|---|---|
| ![Average Temp by Mnth](2_new_bar_mnth_temp_mean.png) | ![Hum by Weathersit](2_displaced_box_weathersit_hum.png) |
| Average Temp is highest for Mnth 7 (0.76) and lowest for Mnth 1 (0.24). | Group medians for Hum vary across Weathersit, ranging from about 0.57 for Weathersit 1 to 0.89 for Weathersit 3. |

## 3. Bike Sharing, outcome `cnt`

| New: **Cnt by Mnth** (rank 4, score 62.6; not generated today) | Displaced: **Cnt vs Windspeed** (rank 5 → 6, score 50.2) |
|---|---|
| ![Cnt by Mnth](3_new_box_mnth_cnt.png) | ![Cnt vs Windspeed](3_displaced_scatter_windspeed_cnt.png) |
| Group medians for Cnt vary across Mnth, ranging from about 1,939.0 for Mnth 1 to 5,446.5 for Mnth 7. | Higher Windspeed tends to be associated with lower Cnt, with a weak negative relationship (correlation -0.23). |

## 4. Bank Marketing, outcome `y`

| New: **Average Y by Day** (rank 4, score 48.6; not generated today) | Displaced: **Average Y by Contact** (rank 5 → 6, score 45.7) |
|---|---|
| ![Average Y by Day](4_new_bar_day_y_mean.png) | ![Average Y by Contact](4_displaced_bar_contact_y_mean.png) |
| Y is highest for Day 1 (28%) and lowest for Day 19 (7%), against 12% overall. | Y is highest for cellular (15%) and lowest for unknown (4%), against 12% overall. |

## 5. NYC Weather 2013, no outcome

| New: **Average Temp by Month** (rank 4, score 81.5; not generated today) | Displaced: **Hour Over Time Hour** (rank 5 → 6, score 75.2) |
|---|---|
| ![Average Temp by Month](5_new_bar_month_temp_mean.png) | ![Hour Over Time Hour](5_displaced_line_time_hour_hour.png) |
| Average Temp is highest for Month 7 (80.1) and lowest for Month 2 (34.3). | Hour shows a moderate repeating pattern over Time Hour, recurring roughly daily (every 24 hours, autocorrelation 0.99). |

## 6. NYC Weather 2013, outcome `temp`

| New: **Average Temp by Month** (rank 3, score 81.5; not generated today) | Displaced: **Pressure vs Temp** (rank 5 → 6, score 52.3) |
|---|---|
| ![Average Temp by Month](6_new_bar_month_temp_mean.png) | ![Pressure vs Temp](6_displaced_scatter_temp_pressure.png) |
| Average Temp is highest for Month 7 (80.1) and lowest for Month 2 (34.3). | Higher Temp tends to be associated with lower Pressure (correlation -0.25), and a curve fits the pattern better than a straight line (weak relationship). |
