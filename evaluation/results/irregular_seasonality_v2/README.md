# Seasonality on irregular time steps: amendment 1 results

Amendment and evaluation: "Amendment 1" in [`evaluation/irregular_seasonality.py`](../../irregular_seasonality.py), committed (37e1206) before the change was implemented or run. Raw output: [`results.txt`](results.txt), from `python -m evaluation.irregular_seasonality --amendment-1`.

The first run ([v1](../irregular_seasonality_v1/README.md)) failed criterion 2, and that verdict stands. The amendment interpolates uneven series only when there are at least 100 observations, which is where the detector's existing sample-size reliability reaches full weight. Shorter uneven series are not checked, as before. Thresholds were unchanged. The noise cells used 1,000 fresh seeds each (20,000 to 20,999).

**Verdict: passed.** All four criteria hold.

| Criterion | Result |
|---|---|
| 1. Detection (jitter 0.15 / 0.30, 500 points) | Pass. The median raw seasonality is 73.8 / 79.5 (it was 0 / 0), seasonality is dominant in 100% / 100% of series, and the median line score is 82.2 / 85.8 (it was 35.4 / 35.0). |
| 2. No new false positives (within 1 point of the same values evenly spaced) | Pass in all 8 cells. White noise is 0.0 / 0.6 / 0.1 / 0.0% vs 4.9 / 0.5 / 0.0 / 0.0% at n = 50 / 100 / 200 / 500. Random walks are 0.0 / 38.5 / 36.6 / 34.5% vs 38.1 / 39.8 / 36.9 / 37.3%. |
| 3. Gaps | Pass (0.3% vs 0.0%). |
| 4. Nothing else moves | Pass. The score dump over all bundled samples and two wide tables is byte-identical, and `python app.py` output is identical. |

Uneven series with fewer than 100 points still get no seasonality check. About a third of random walks get a nonzero seasonality signal whether or not they are evenly spaced. That weakness predates this change and is not fixed by it.
