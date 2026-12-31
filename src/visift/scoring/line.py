from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import levene, pearsonr, spearmanr
from scipy.stats import t as student_t

from visift.types import Candidate, DatasetProfile, ScoreResult
from visift.value_normalization import offsets_differ, to_datetimes

# ==================================================
# SEMANTIC TYPES
# ==================================================

NUMERIC_TYPES = {"numeric_continuous", "numeric_discrete"}

TIME_TYPES = {"datetime", "temporal"}


# ==================================================
# STATISTICAL RELIABILITY
# ==================================================

CORRELATION_STRONG_P = 0.001
CORRELATION_WEAK_P = 0.05
CORRELATION_MIN_RELIABILITY = 0.20

VOLATILITY_STRONG_P = 0.001
VOLATILITY_WEAK_P = 0.10


# ==================================================
# GENERAL HELPERS
# ==================================================


def clamp(value: float, minimum: float = 0, maximum: float = 100) -> float:
    """
    Keep a score between 0 and 100.
    """

    return max(minimum, min(value, maximum))


def piecewise_score(value: float, points: Sequence[tuple[float, float]]) -> float:
    """
    Map a numeric statistic to a calibrated 0-100
    score using linear interpolation.
    """

    try:
        value = float(value)
    except (TypeError, ValueError):
        return 0

    if not np.isfinite(value):
        return 0

    if value <= points[0][0]:
        return float(points[0][1])

    if value >= points[-1][0]:
        return float(points[-1][1])

    for (x0, y0), (x1, y1) in zip(points, points[1:], strict=False):
        if x0 <= value <= x1:
            if x1 == x0:
                return float(y1)

            fraction = (value - x0) / (x1 - x0)

            return float(y0 + fraction * (y1 - y0))

    return 0


def correlation_reliability_score(p_value: float) -> float:
    """
    Convert a trend-correlation p-value into a
    reliability multiplier.

    This mirrors the conservative calibration used
    by Visift's scatter scorer so chance correlations
    in small temporal samples do not receive full
    credit.
    """

    if p_value is None or not np.isfinite(p_value):
        return CORRELATION_MIN_RELIABILITY

    if p_value <= CORRELATION_STRONG_P:
        return 1.0

    if p_value >= CORRELATION_WEAK_P:
        return CORRELATION_MIN_RELIABILITY

    log_strong = np.log10(CORRELATION_STRONG_P)

    log_weak = np.log10(CORRELATION_WEAK_P)

    log_p = np.log10(p_value)

    position: float = (log_weak - log_p) / (log_weak - log_strong)

    position = clamp(position, 0, 1)

    return float(
        CORRELATION_MIN_RELIABILITY + (1 - CORRELATION_MIN_RELIABILITY) * position
    )


def significance_reliability_score(
    p_value: float,
    weak_p: float = VOLATILITY_WEAK_P,
    strong_p: float = VOLATILITY_STRONG_P,
) -> float:
    """
    Convert a corrected p-value into a 0-1
    reliability multiplier.

    Unlike correlation reliability, this reaches
    zero for unsupported regime-change evidence.
    """

    if p_value is None or not np.isfinite(p_value):
        return 0

    if p_value <= strong_p:
        return 1.0

    if p_value >= weak_p:
        return 0.0

    log_strong = np.log10(strong_p)

    log_weak = np.log10(weak_p)

    log_p = np.log10(p_value)

    position = (log_weak - log_p) / (log_weak - log_strong)

    return float(clamp(position, 0, 1))


def get_semantic_type(profile: DatasetProfile, column_name: str) -> str | None:
    """
    Get the semantic type of a column from
    the dataset profile.
    """

    for column in profile["column_profiles"]:
        if column["name"] == column_name:
            return column["semantic_type"]

    return None


# ==================================================
# SEMANTIC FIT
# ==================================================


def semantic_fit_score(x_type: str | None, y_type: str | None) -> float:
    """
    Score how naturally the semantic types fit
    a line chart.
    """

    if x_type in TIME_TYPES and y_type == "numeric_continuous":
        return 100

    if x_type in TIME_TYPES and y_type == "numeric_discrete":
        return 90

    return 0


# ==================================================
# TEMPORAL DATA PREPARATION
# ==================================================


def prepare_temporal_data(
    df: pd.DataFrame, x: str, y: str, x_type: str | None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Prepare a temporal/numeric pair for line-chart
    analysis.

    Datetimes are converted into elapsed days.
    Numeric temporal fields such as years are kept
    as numeric values.

    Duplicate time points are aggregated by mean.
    """

    clean = df[[x, y]].copy()

    clean[y] = pd.to_numeric(clean[y], errors="coerce")

    if x_type == "datetime":
        clean[x] = to_datetimes(clean[x])

    elif x_type == "temporal":
        clean[x] = pd.to_numeric(clean[x], errors="coerce")

    else:
        return (pd.DataFrame(), pd.DataFrame())

    clean = clean.replace([np.inf, -np.inf], np.nan)

    clean = clean.dropna(subset=[x, y])

    if clean.empty:
        return (clean, pd.DataFrame())

    clean = clean.sort_values(x)

    # -----------------------------------
    # Convert time into a numeric axis
    # -----------------------------------

    if x_type == "datetime":
        first_time = clean[x].min()

        clean["_time_numeric"] = (clean[x] - first_time).dt.total_seconds() / 86400

    else:
        clean["_time_numeric"] = clean[x].astype(float)

    # -----------------------------------
    # Aggregate duplicate timestamps
    # -----------------------------------

    trend_data = (
        clean.groupby("_time_numeric", as_index=False)[y]
        .mean()
        .sort_values("_time_numeric")
        .reset_index(drop=True)
    )

    return (clean, trend_data)


# ==================================================
# VISUALIZATION QUALITY
# ==================================================


def data_quality_score(total_rows: int, complete_rows: int) -> float:
    """
    Score the percentage of usable temporal/numeric
    observations.
    """

    if total_rows == 0:
        return 0

    completeness = complete_rows / total_rows

    return completeness * 100


def observation_support_score(n: int) -> float:
    """
    Score the number of complete observations.
    """

    if n < 3:
        return 0

    if n < 10:
        return 20

    if n < 20:
        return 40

    if n < 30:
        return 60

    if n < 50:
        return 75

    if n < 100:
        return 90

    return 100


def time_point_support_score(unique_time_points: int) -> float:
    """
    Score how many distinct temporal positions are
    available for detecting temporal patterns.
    """

    if unique_time_points <= 1:
        return 0

    if unique_time_points < 3:
        return 20

    if unique_time_points < 5:
        return 40

    if unique_time_points < 10:
        return 60

    if unique_time_points < 20:
        return 75

    if unique_time_points < 50:
        return 90

    return 100


def sample_support_score(observation_count: int, unique_time_points: int) -> float:
    """
    Combine raw sample size with the number of
    distinct time points.

    Distinct temporal positions matter more than
    repeated observations at only a few dates.
    """

    observation_score = observation_support_score(observation_count)

    time_score = time_point_support_score(unique_time_points)

    return 0.40 * observation_score + 0.60 * time_score


def readability_score(unique_time_points: int) -> float:
    """
    Estimate how readable a line chart would be
    based on the number of distinct time points.
    """

    if unique_time_points <= 1:
        return 0

    if unique_time_points == 2:
        return 30

    if unique_time_points <= 5:
        return 60

    if unique_time_points <= 200:
        return 100

    if unique_time_points <= 500:
        return 95

    if unique_time_points <= 1000:
        return 85

    if unique_time_points <= 2500:
        return 70

    return 55


# ==================================================
# DETRENDING
# ==================================================


def detrend_values(trend_data: pd.DataFrame, y: str) -> np.ndarray:
    """
    Remove the best-fitting linear trend from the
    time series.

    Seasonality, level-shift, and volatility
    detectors operate primarily on these residuals
    so that a simple upward/downward trend is not
    mistaken for another temporal pattern.
    """

    if len(trend_data) < 3:
        return np.array([], dtype=float)

    time_values = trend_data["_time_numeric"].to_numpy(dtype=float)

    y_values = trend_data[y].to_numpy(dtype=float)

    if np.std(time_values) == 0:
        return y_values - np.mean(y_values)

    slope, intercept = np.polyfit(time_values, y_values, 1)

    fitted = slope * time_values + intercept

    residuals = y_values - fitted

    return residuals


# ==================================================
# TREND SIGNAL
# ==================================================


def trend_signal_score(trend_data: pd.DataFrame, y: str) -> dict[str, Any]:
    """
    Estimate monotonic temporal trend strength.

    Pearson captures linear trend and Spearman
    captures monotonic trend. The stronger absolute
    relationship is selected, then calibrated using
    its p-value so chance correlations in small
    samples are discounted.
    """

    if len(trend_data) < 3:
        return {
            "signal": 0,
            "raw_signal": 0,
            "reliability": 0,
            "p_value": 1,
            "pearson": 0,
            "pearson_p": 1,
            "spearman": 0,
            "spearman_p": 1,
            "direction": "insufficient",
        }

    time_values = trend_data["_time_numeric"].to_numpy(dtype=float)

    y_values = trend_data[y].to_numpy(dtype=float)

    if np.unique(time_values).size <= 1 or np.unique(y_values).size <= 1:
        return {
            "signal": 0,
            "raw_signal": 0,
            "reliability": 0,
            "p_value": 1,
            "pearson": 0,
            "pearson_p": 1,
            "spearman": 0,
            "spearman_p": 1,
            "direction": "none",
        }

    try:
        pearson, pearson_p = pearsonr(time_values, y_values)
    except Exception:
        pearson, pearson_p = 0, 1

    try:
        spearman, spearman_p = spearmanr(time_values, y_values)
    except Exception:
        spearman, spearman_p = 0, 1

    if not np.isfinite(pearson):
        pearson = 0

    if not np.isfinite(pearson_p):
        pearson_p = 1

    if not np.isfinite(spearman):
        spearman = 0

    if not np.isfinite(spearman_p):
        spearman_p = 1

    if abs(pearson) >= abs(spearman):
        strongest = pearson
        selected_p = pearson_p

    else:
        strongest = spearman
        selected_p = spearman_p

    raw_signal = abs(strongest) * 100

    reliability = correlation_reliability_score(selected_p)

    signal = raw_signal * reliability

    if strongest > 0.05:
        direction = "upward"

    elif strongest < -0.05:
        direction = "downward"

    else:
        direction = "flat"

    return {
        "signal": float(clamp(signal)),
        "raw_signal": float(raw_signal),
        "reliability": float(reliability),
        "p_value": float(selected_p),
        "pearson": float(pearson),
        "pearson_p": float(pearson_p),
        "spearman": float(spearman),
        "spearman_p": float(spearman_p),
        "direction": direction,
    }


# ==================================================
# SAMPLING REGULARITY
# ==================================================


def temporal_sampling_regularity(trend_data: pd.DataFrame) -> dict[str, Any]:
    """
    Estimate whether temporal observations are
    approximately evenly spaced.

    Frequency-based seasonality detection is only
    meaningful when spacing is reasonably regular.

    Returns:
        is_regular
        median_interval
        relative_interval_variation
    """

    if len(trend_data) < 4:
        return {"is_regular": False, "median_interval": 0, "relative_variation": 0}

    time_values = trend_data["_time_numeric"].to_numpy(dtype=float)

    differences = np.diff(time_values)

    differences = differences[differences > 0]

    if len(differences) == 0:
        return {"is_regular": False, "median_interval": 0, "relative_variation": 0}

    median_interval = float(np.median(differences))

    if median_interval <= 0:
        return {"is_regular": False, "median_interval": 0, "relative_variation": 0}

    median_deviation = float(np.median(np.abs(differences - median_interval)))

    relative_variation = median_deviation / median_interval

    is_regular = relative_variation <= 0.10

    return {
        "is_regular": bool(is_regular),
        "median_interval": (median_interval),
        "relative_variation": float(relative_variation),
    }


# ==================================================
# SEASONALITY SIGNAL
# ==================================================

# An irregular grid is interpolated only when it needs at most this many
# grid points per observation; beyond that, more than half of the grid
# would be drawn across gaps (pre-registered in
# evaluation/irregular_seasonality.py).
MAX_GRID_POINTS_PER_OBSERVATION = 2

# Uneven series are interpolated only from this many observations, where the
# sample-size reliability below reaches full weight; shorter ones are not
# checked (amendment 1 in evaluation/irregular_seasonality.py: with ~50
# points, interpolated noise looked seasonal more often than evenly spaced
# noise).
MIN_OBSERVATIONS_TO_INTERPOLATE = 100


def evenly_spaced_residuals(
    trend_data: pd.DataFrame, residuals: np.ndarray, step: float, observations: int
) -> np.ndarray | None:
    """
    Linearly interpolate residuals observed at irregular times onto an
    evenly spaced grid from the first to the last time point, one median
    time step apart, so the FFT and autocorrelation checks can run on them.
    None when the grid would be mostly gaps.
    """

    time_values = trend_data["_time_numeric"].to_numpy(dtype=float)

    span = float(time_values[-1] - time_values[0])

    points = int(np.floor(span / step)) + 1

    if points > MAX_GRID_POINTS_PER_OBSERVATION * observations:
        return None

    grid = time_values[0] + step * np.arange(points)

    return np.interp(grid, time_values, residuals)


def autocorrelation_at_lag(values: np.ndarray, lag: int) -> float:
    """
    Calculate correlation between a series and
    itself shifted by a specified lag.
    """

    values = np.asarray(values, dtype=float)

    if lag <= 0 or lag >= len(values):
        return 0

    left = values[:-lag]

    right = values[lag:]

    if len(left) < 3 or np.std(left) == 0 or np.std(right) == 0:
        return 0

    correlation = np.corrcoef(left, right)[0, 1]

    if not np.isfinite(correlation):
        return 0

    return float(correlation)


def red_noise_peak_p_value(
    centered: np.ndarray,
    spectrum: np.ndarray,
    frequencies: np.ndarray,
    peak_index: int,
    candidate_count: int,
) -> float:
    """
    Chance that red noise alone produces a spectral
    peak this strong at one of the candidate
    frequencies.

    Series that wander (random walks, strongly
    autocorrelated noise) put most of their power at
    low frequencies, so their strongest "cycle" looks
    convincing against a white-noise yardstick. Here
    the peak is compared with an AR(1) background
    instead. The candidate cycle is removed first, so
    a real cycle does not inflate the background it is
    tested against, and the AR(1) coefficient is the
    lag-1 autocorrelation of what is left (negative
    values count as white noise). The background is
    scaled to the average power of the remaining
    frequencies.

    Under the background, a frequency's power divided
    by its expected power is exponentially
    distributed, so the largest of the candidates
    reaches the observed ratio with probability
    1 - (1 - exp(-ratio)) ** candidate_count.

    ``spectrum`` is the real FFT of ``centered``,
    zero frequency included. ``frequencies`` excludes
    the zero frequency, and ``peak_index`` indexes it.
    """

    n = len(centered)

    power = np.abs(spectrum[1:]) ** 2

    remainder_spectrum = spectrum.copy()

    remainder_spectrum[peak_index + 1] = 0

    remainder = np.fft.irfft(remainder_spectrum, n=n)

    coefficient = max(0.0, autocorrelation_at_lag(remainder, 1))

    # AR(1) spectral shape, up to a constant factor.

    shape = 1 / (1 + coefficient**2 - 2 * coefficient * np.cos(2 * np.pi * frequencies))

    remaining_power = np.delete(power, peak_index)

    remaining_shape = np.delete(shape, peak_index)

    if len(remaining_power) == 0 or np.mean(remaining_power) <= 0:
        return 0.0

    expected_peak_power = (
        shape[peak_index] * np.mean(remaining_power) / np.mean(remaining_shape)
    )

    ratio = float(power[peak_index] / expected_peak_power)

    p_value = -np.expm1(candidate_count * np.log1p(-np.exp(-ratio)))

    return float(min(1.0, max(0.0, p_value)))


def seasonality_signal_score(
    trend_data: pd.DataFrame, residuals: np.ndarray
) -> dict[str, Any]:
    """
    Detect repeating temporal behavior using a
    combination of spectral concentration and
    autocorrelation.

    Procedure:

    1. Remove the linear trend.
    2. Check the time spacing. Irregularly spaced
       residuals are linearly interpolated onto an
       evenly spaced grid whose step is the median time
       step (see evenly_spaced_residuals).
    3. Use an FFT to find the strongest repeating
       frequency.
    4. Estimate its period.
    5. Confirm the pattern using autocorrelation
       near that period.

    Requiring both spectral concentration and
    autocorrelation makes the detector conservative
    against ordinary white noise. The autocorrelation
    must be positive, since a repeating pattern
    matches itself one period later, and the peak
    must stand out from a red-noise background (see
    red_noise_peak_p_value), so that series which
    merely wander, such as random walks, are not
    reported as seasonal.
    """

    n = len(residuals)

    default_result = {
        "signal": 0,
        "peak_power_ratio": 0,
        "autocorrelation": 0,
        "period_observations": 0,
        "period_temporal_units": 0,
        "regular_sampling": False,
        "red_noise_p_value": 1.0,
    }

    if n < 40:
        return default_result

    if len(trend_data) != n:
        return default_result

    if np.std(residuals) <= 1e-12:
        return default_result

    regularity = temporal_sampling_regularity(trend_data)

    if regularity["median_interval"] <= 0:
        return default_result

    observations = n

    if not regularity["is_regular"]:
        if observations < MIN_OBSERVATIONS_TO_INTERPOLATE:
            return default_result

        grid_residuals = evenly_spaced_residuals(
            trend_data, residuals, regularity["median_interval"], observations
        )

        if grid_residuals is None:
            return default_result

        residuals = grid_residuals

        n = len(residuals)

    centered = residuals - np.mean(residuals)

    # -----------------------------------
    # Frequency spectrum
    # -----------------------------------

    spectrum = np.fft.rfft(centered)

    power = np.abs(spectrum) ** 2

    frequencies = np.fft.rfftfreq(n, d=1.0)

    # Remove zero frequency.

    frequencies = frequencies[1:]

    power = power[1:]

    if len(power) == 0:
        return default_result

    # -----------------------------------
    # Only consider periods where at
    # least two cycles are present and
    # each cycle spans at least 3 points.
    # -----------------------------------

    valid = frequencies > 0

    periods = np.zeros_like(frequencies)

    periods[valid] = 1 / frequencies[valid]

    valid = valid & (periods >= 3) & (periods <= n / 2)

    if not np.any(valid):
        return default_result

    valid_power = power[valid]

    valid_periods = periods[valid]

    total_power = float(np.sum(power))

    if total_power <= 0:
        return default_result

    best_index = int(np.argmax(valid_power))

    peak_power = float(valid_power[best_index])

    period_observations = float(valid_periods[best_index])

    peak_power_ratio = peak_power / total_power

    # -----------------------------------
    # Confirm the frequency-domain signal
    # with autocorrelation.
    # -----------------------------------

    lag = int(round(period_observations))

    lag = max(2, min(lag, n - 2))

    autocorrelation = autocorrelation_at_lag(centered, lag)

    # -----------------------------------
    # Conservative normalization
    # -----------------------------------

    # White noise generally has diffuse spectral
    # power. Require at least 8% of residual power
    # to concentrate at one repeating frequency.

    spectral_score = clamp((peak_power_ratio - 0.08) / (0.35 - 0.08) * 100)

    # Require meaningful repeated similarity at
    # the inferred lag. A pattern that repeats
    # matches itself one period later, so the
    # correlation must be positive.

    autocorrelation_score = clamp((autocorrelation - 0.30) / (0.80 - 0.30) * 100)

    # Both forms of evidence must be present.

    if spectral_score <= 0 or autocorrelation_score <= 0:
        signal: float = 0

    else:
        signal = np.sqrt(spectral_score * autocorrelation_score)

    # Small temporal samples produce much noisier
    # spectral peaks and autocorrelations. Gradually
    # restore full seasonality confidence between
    # 40 and 100 observations.

    sample_reliability = min(1.0, np.sqrt(max(0.0, (observations - 30) / 70)))

    signal = signal * sample_reliability

    # Series that wander concentrate their power at
    # low frequencies without repeating. Only count
    # a peak that stands out from red noise, with the
    # same significance mapping as the level-shift
    # and volatility detectors.

    red_noise_p_value = 1.0

    if signal > 0:
        red_noise_p_value = red_noise_peak_p_value(
            centered,
            spectrum,
            frequencies,
            peak_index=int(np.flatnonzero(valid)[best_index]),
            candidate_count=int(np.sum(valid)),
        )

        signal = signal * significance_reliability_score(red_noise_p_value)

    period_temporal_units = period_observations * regularity["median_interval"]

    return {
        "signal": float(clamp(signal)),
        "peak_power_ratio": float(peak_power_ratio),
        "autocorrelation": float(autocorrelation),
        "period_observations": float(period_observations),
        "period_temporal_units": float(period_temporal_units),
        "regular_sampling": bool(regularity["is_regular"]),
        "red_noise_p_value": float(red_noise_p_value),
    }


# ==================================================
# LEVEL-SHIFT SIGNAL
# ==================================================


def pooled_standard_deviation(left: np.ndarray, right: np.ndarray) -> float:
    """
    Calculate pooled standard deviation for two
    temporal segments.
    """

    left = np.asarray(left, dtype=float)

    right = np.asarray(right, dtype=float)

    if len(left) < 2 or len(right) < 2:
        return 0

    left_variance = np.var(left, ddof=1)

    right_variance = np.var(right, ddof=1)

    numerator = (len(left) - 1) * left_variance + (len(right) - 1) * right_variance

    denominator = len(left) + len(right) - 2

    if denominator <= 0:
        return 0

    pooled_variance = numerator / denominator

    if pooled_variance <= 0:
        return 0

    return float(np.sqrt(pooled_variance))


def level_shift_signal_score(trend_data: pd.DataFrame, y: str) -> dict[str, Any]:
    """
    Detect an abrupt persistent change in temporal
    level while controlling for a smooth linear
    trend.

    For each candidate split, fit:

        y = intercept + slope * time + step

    The step coefficient measures a level change
    beyond what a global trend already explains.

    Its effect size is combined with a Bonferroni-
    corrected significance reliability score. This
    prevents smooth trends and small-sample chance
    splits from being mislabeled as change points.
    """

    n = len(trend_data)

    default_result = {
        "signal": 0,
        "effect_size": 0,
        "p_value": 1,
        "adjusted_p_value": 1,
        "reliability": 0,
        "split_fraction": 0,
        "step": 0.0,
        "split_index": None,
        "before_mean": None,
        "after_mean": None,
    }

    if n < 30:
        return default_result

    time_values = trend_data["_time_numeric"].to_numpy(dtype=float)

    values = trend_data[y].to_numpy(dtype=float)

    if np.std(values) <= 1e-12 or np.std(time_values) <= 1e-12:
        return default_result

    time_standardized = (time_values - np.mean(time_values)) / np.std(time_values)

    split_fractions = [0.25, 0.33, 0.50, 0.67, 0.75]

    candidates = []

    for split_fraction in split_fractions:
        split_index = int(round(n * split_fraction))

        if split_index < 8 or (n - split_index) < 8:
            continue

        step_indicator = np.zeros(n, dtype=float)

        step_indicator[split_index:] = 1.0

        design = np.column_stack([np.ones(n), time_standardized, step_indicator])

        try:
            xtx_inverse = np.linalg.inv(design.T @ design)

        except np.linalg.LinAlgError:
            continue

        coefficients = xtx_inverse @ design.T @ values

        fitted = design @ coefficients

        residuals = values - fitted

        degrees_of_freedom = n - design.shape[1]

        if degrees_of_freedom <= 0:
            continue

        residual_variance = np.sum(residuals**2) / degrees_of_freedom

        if residual_variance <= 0 or not np.isfinite(residual_variance):
            continue

        step_standard_error = np.sqrt(residual_variance * xtx_inverse[2, 2])

        residual_sd = np.sqrt(residual_variance)

        if step_standard_error <= 0 or residual_sd <= 0:
            continue

        step_coefficient = coefficients[2]

        t_statistic = step_coefficient / step_standard_error

        p_value = 2 * student_t.sf(abs(t_statistic), degrees_of_freedom)

        if not np.isfinite(p_value):
            p_value = 1.0

        effect_size = abs(step_coefficient) / residual_sd

        candidates.append(
            {
                "split_fraction": split_fraction,
                "effect_size": effect_size,
                "p_value": float(p_value),
                "step": float(step_coefficient),
                "split_index": split_index,
                "before_mean": float(np.mean(values[:split_index])),
                "after_mean": float(np.mean(values[split_index:])),
            }
        )

    if not candidates:
        return default_result

    comparison_count = len(candidates)

    strongest: dict[str, Any] | None = None

    for candidate in candidates:
        adjusted_p = min(1.0, candidate["p_value"] * comparison_count)

        reliability = significance_reliability_score(
            adjusted_p, weak_p=0.01, strong_p=0.0001
        )

        effect_score = piecewise_score(
            candidate["effect_size"],
            [(0.35, 0), (0.50, 10), (1.00, 40), (2.00, 80), (3.00, 100)],
        )

        signal = effect_score * reliability

        enriched = {
            **candidate,
            "adjusted_p_value": adjusted_p,
            "reliability": reliability,
            "signal": signal,
        }

        if strongest is None or enriched["signal"] > strongest["signal"]:
            strongest = enriched

    # The early return above guarantees at least one candidate.
    assert strongest is not None

    return {
        "signal": float(clamp(strongest["signal"])),
        "effect_size": float(strongest["effect_size"]),
        "p_value": float(strongest["p_value"]),
        "adjusted_p_value": float(strongest["adjusted_p_value"]),
        "reliability": float(strongest["reliability"]),
        "split_fraction": float(strongest["split_fraction"]),
        # For the takeaway only: the level change in y's units beyond the
        # linear trend, the first row after the split, and y's plain average
        # on each side (which can differ much less than the step when the
        # trend runs against it).
        "step": float(strongest["step"]),
        "split_index": int(strongest["split_index"]),
        "before_mean": float(strongest["before_mean"]),
        "after_mean": float(strongest["after_mean"]),
    }


# ==================================================
# VOLATILITY-SHIFT SIGNAL
# ==================================================


def robust_scale(values: np.ndarray) -> float:
    """
    Estimate dispersion using the median absolute
    deviation.

    The 1.4826 factor makes MAD approximately
    comparable to standard deviation for normal data.
    """

    values = np.asarray(values, dtype=float)

    if len(values) == 0:
        return 0

    median = np.median(values)

    mad = np.median(np.abs(values - median))

    return float(1.4826 * mad)


def volatility_shift_signal_score(residuals: np.ndarray) -> dict[str, Any]:
    """
    Detect a sustained change in temporal variance.

    Robust dispersion ratios describe effect size.
    Brown-Forsythe tests provide statistical
    reliability. Because several candidate split
    points are scanned, p-values are Bonferroni
    corrected before they can contribute signal.

    This sharply reduces chance volatility regimes
    in small samples while preserving large,
    persistent variance changes.
    """

    values = np.asarray(residuals, dtype=float)

    n = len(values)

    default_result = {
        "signal": 0,
        "raw_signal": 0,
        "reliability": 0,
        "p_value": 1,
        "adjusted_p_value": 1,
        "dispersion_ratio": 1,
        "split_fraction": 0,
        "left_scale": 0,
        "right_scale": 0,
        "split_index": None,
    }

    if n < 30:
        return default_result

    split_fractions = [0.25, 0.33, 0.50, 0.67, 0.75]

    candidates = []

    epsilon = 1e-12

    for split_fraction in split_fractions:
        split_index = int(round(n * split_fraction))

        if split_index < 10 or (n - split_index) < 10:
            continue

        left = values[:split_index]

        right = values[split_index:]

        left_scale = robust_scale(left)

        right_scale = robust_scale(right)

        larger = max(left_scale, right_scale)

        smaller = max(min(left_scale, right_scale), epsilon)

        ratio = larger / smaller

        raw_signal = clamp((ratio - 1.50) / (4.00 - 1.50) * 100)

        try:
            with np.errstate(divide="ignore", invalid="ignore"):
                _, p_value = levene(left, right, center="median")

        except Exception:
            p_value = 1.0

        if not np.isfinite(p_value):
            p_value = 1.0

        candidates.append(
            {
                "split_fraction": split_fraction,
                "split_index": split_index,
                "left_scale": left_scale,
                "right_scale": right_scale,
                "dispersion_ratio": ratio,
                "raw_signal": raw_signal,
                "p_value": float(p_value),
            }
        )

    if not candidates:
        return default_result

    comparison_count = len(candidates)

    strongest: dict[str, Any] | None = None

    for candidate in candidates:
        adjusted_p = min(1.0, candidate["p_value"] * comparison_count)

        reliability = significance_reliability_score(adjusted_p)

        signal = candidate["raw_signal"] * reliability

        enriched = {
            **candidate,
            "adjusted_p_value": adjusted_p,
            "reliability": reliability,
            "signal": signal,
        }

        if strongest is None or enriched["signal"] > strongest["signal"]:
            strongest = enriched

    # The early return above guarantees at least one candidate.
    assert strongest is not None

    return {
        "signal": float(clamp(strongest["signal"])),
        "raw_signal": float(strongest["raw_signal"]),
        "reliability": float(strongest["reliability"]),
        "p_value": float(strongest["p_value"]),
        "adjusted_p_value": float(strongest["adjusted_p_value"]),
        "dispersion_ratio": float(strongest["dispersion_ratio"]),
        "split_fraction": float(strongest["split_fraction"]),
        "left_scale": float(strongest["left_scale"]),
        "right_scale": float(strongest["right_scale"]),
        "split_index": int(strongest["split_index"]),
    }


# ==================================================
# SUPPORT ADJUSTMENT
# ==================================================


def adjust_signal_for_support(signal: float, support: float) -> float:
    """
    Reduce confidence in temporal patterns when
    sample support is weak.

    The square-root adjustment avoids overly harsh
    penalties while still reducing small-sample
    confidence.
    """

    reliability = (support / 100) ** 0.5

    return signal * reliability


# ==================================================
# COMBINED TEMPORAL SIGNAL
# ==================================================


def temporal_signal_score(
    trend_data: pd.DataFrame, y: str, support: float
) -> dict[str, Any]:
    """
    Detect multiple forms of temporal structure.

    Supported patterns:

        trend
        seasonality
        level shift
        volatility shift

    Signals are NOT added together because these
    detectors may capture overlapping evidence.

    The strongest supported temporal pattern
    determines the overall temporal signal.
    """

    trend = trend_signal_score(trend_data, y)

    residuals = detrend_values(trend_data, y)

    seasonality = seasonality_signal_score(trend_data, residuals)

    level_shift = level_shift_signal_score(trend_data, y)

    volatility = volatility_shift_signal_score(residuals)

    raw_signals = {
        "trend": (trend["signal"]),
        "seasonality": (seasonality["signal"]),
        "level_shift": (level_shift["signal"]),
        "volatility_shift": (volatility["signal"]),
    }

    adjusted_signals = {
        pattern: (adjust_signal_for_support(signal, support))
        for (pattern, signal) in raw_signals.items()
    }

    dominant_pattern = max(
        adjusted_signals, key=lambda pattern: adjusted_signals[pattern]
    )

    final_signal = adjusted_signals[dominant_pattern]

    return {
        "signal": float(clamp(final_signal)),
        "dominant_pattern": (dominant_pattern),
        "trend_signal": float(adjusted_signals["trend"]),
        "seasonality_signal": float(adjusted_signals["seasonality"]),
        "level_shift_signal": float(adjusted_signals["level_shift"]),
        "volatility_shift_signal": float(adjusted_signals["volatility_shift"]),
        "raw_trend_signal": float(raw_signals["trend"]),
        "raw_seasonality_signal": float(raw_signals["seasonality"]),
        "raw_level_shift_signal": float(raw_signals["level_shift"]),
        "raw_volatility_shift_signal": float(raw_signals["volatility_shift"]),
        "pearson": (trend["pearson"]),
        "spearman": (trend["spearman"]),
        "direction": (trend["direction"]),
        "trend_reliability": (trend["reliability"]),
        "trend_p_value": (trend["p_value"]),
        "raw_linear_trend_signal": (trend["raw_signal"]),
        "seasonality": (seasonality),
        "level_shift": (level_shift),
        "volatility": (volatility),
    }


# ==================================================
# FINAL RECOMMENDATION SCORE
# ==================================================


def combine_quality_and_signal(
    semantic_fit: float,
    readability: float,
    quality: float,
    support: float,
    signal: float,
) -> tuple[float, float]:
    """
    Combine visualization suitability with
    temporal insight strength.
    """

    visualization_quality = (
        0.30 * semantic_fit + 0.20 * readability + 0.20 * quality + 0.30 * support
    )

    signal_multiplier = 0.35 + 0.65 * (signal / 100)

    final_score = visualization_quality * signal_multiplier

    return (final_score, visualization_quality)


# ==================================================
# LINE CHART SCORER
# ==================================================


def _significant(value: float | None) -> float | None:
    """value to six significant digits (a step can be 0.0004 or 40,000)."""

    return None if value is None else float(f"{value:.6g}")


def _time_label(
    clean: pd.DataFrame,
    trend_data: pd.DataFrame,
    x: str,
    x_type: str | None,
    index: int | None,
    zone: str,
) -> str | float | None:
    """The x value at row index of the time series: a date for datetimes, followed by
    zone."""

    if index is None or index >= len(trend_data):
        return None
    elapsed = float(trend_data["_time_numeric"].iloc[index])
    if x_type == "datetime":
        # The row's own timestamp (elapsed days were computed from it).
        moment = clean.loc[clean["_time_numeric"] == elapsed, x].iloc[0]
        if moment == moment.normalize():
            return f"{moment.date()}{zone}"
        return f"{moment.strftime('%Y-%m-%d %H:%M')}{zone}"
    return elapsed


def _trend_ends(
    clean: pd.DataFrame,
    trend_data: pd.DataFrame,
    x: str,
    y: str,
    x_type: str | None,
    zone: str,
) -> dict[str, Any]:
    """
    A straight-line fit's value at the first and last time point, and those
    time points, for the takeaway ("from about 197.0 (2007) to about 202.8
    (2009)"). Scores do not use them.
    """

    ends: dict[str, Any] = {
        "trend_start": None,
        "trend_end": None,
        "trend_start_value": None,
        "trend_end_value": None,
    }
    if len(trend_data) < 3:
        return ends
    times = trend_data["_time_numeric"].to_numpy(dtype=float)
    values = trend_data[y].to_numpy(dtype=float)
    if np.unique(times).size <= 1:
        return ends
    slope, intercept = np.polyfit(times, values, 1)
    last = len(trend_data) - 1
    ends.update(
        {
            "trend_start": _time_label(clean, trend_data, x, x_type, 0, zone),
            "trend_end": _time_label(clean, trend_data, x, x_type, last, zone),
            "trend_start_value": _significant(intercept + slope * times[0]),
            "trend_end_value": _significant(intercept + slope * times[last]),
        }
    )
    return ends


def _volatility_direction(volatility: Mapping[str, Any]) -> str | None:
    if volatility["split_index"] is None:
        return None
    return "up" if volatility["right_scale"] > volatility["left_scale"] else "down"


def score_line_chart(
    df: pd.DataFrame, candidate: Candidate, profile: DatasetProfile
) -> ScoreResult:
    """
    Score one line-chart candidate from 0 to 100.

    The score combines:

        visualization suitability
        +
        strongest supported temporal pattern

    Temporal patterns currently include:

        trend
        seasonality
        level shift
        volatility shift
    """

    x = candidate["x"]

    y = candidate["y"]

    x_type = get_semantic_type(profile, x)

    y_type = get_semantic_type(profile, y)

    semantic_fit = semantic_fit_score(x_type, y_type)

    (clean, trend_data) = prepare_temporal_data(df, x, y, x_type)

    # Dates in UTC because their offsets differ don't show the times in the file.
    in_utc = x_type == "datetime" and offsets_differ(df[x], clean[x])
    zone = " UTC" if in_utc else ""

    complete_count = len(clean)

    unique_time_points = len(trend_data)

    quality = data_quality_score(len(df), complete_count)

    support = sample_support_score(complete_count, unique_time_points)

    readability = readability_score(unique_time_points)

    temporal = temporal_signal_score(trend_data, y, support)

    signal = temporal["signal"]

    (final_score, visualization_quality) = combine_quality_and_signal(
        semantic_fit, readability, quality, support, signal
    )

    # -----------------------------------
    # Temporal span
    # -----------------------------------

    if unique_time_points > 1:
        temporal_span = (
            trend_data["_time_numeric"].max() - trend_data["_time_numeric"].min()
        )

    else:
        temporal_span = 0

    if x_type == "datetime":
        span_description = f"{temporal_span:.1f} days"

    else:
        span_description = f"{temporal_span:.1f} temporal units"

    # -----------------------------------
    # Human-readable evidence
    # -----------------------------------

    reasons = [
        (f"X semantic type: {x_type}."),
        (f"Y semantic type: {y_type}."),
        (f"Semantic fit for line chart: {semantic_fit:.1f}/100."),
        (f"{complete_count} complete observations."),
        (f"{unique_time_points} distinct time points."),
        (f"Temporal span: {span_description}."),
        (f"Data completeness: {quality:.1f}%."),
        (f"Pearson time correlation: {temporal['pearson']:.3f}."),
        (f"Spearman time correlation: {temporal['spearman']:.3f}."),
        (f"Trend reliability: {temporal['trend_reliability'] * 100:.1f}%."),
        (f"Trend signal: {temporal['trend_signal']:.1f}/100."),
        (f"Seasonality signal: {temporal['seasonality_signal']:.1f}/100."),
        (f"Level-shift signal: {temporal['level_shift_signal']:.1f}/100."),
        (f"Volatility-shift signal: {temporal['volatility_shift_signal']:.1f}/100."),
        (
            "Strongest temporal pattern: "
            f"{temporal['dominant_pattern'].replace('_', ' ')}."
        ),
        (f"Overall temporal signal: {signal:.1f}/100."),
    ]

    # Add pattern-specific evidence.

    if temporal["seasonality"]["signal"] > 0:
        reasons.append(
            "Estimated repeating period: "
            f"{temporal['seasonality']['period_temporal_units']:.1f} "
            "temporal units."
        )

        if not temporal["seasonality"]["regular_sampling"]:
            reasons.append(
                "Time steps are uneven, so seasonality was checked on an "
                "evenly spaced, interpolated copy of the series."
            )

        reasons.append(
            "Seasonal autocorrelation: "
            f"{temporal['seasonality']['autocorrelation']:.3f}."
        )

    if temporal["level_shift"]["signal"] > 0:
        reasons.append(
            "Strongest level-shift effect size: "
            f"{temporal['level_shift']['effect_size']:.2f}."
        )

        reasons.append(
            "Level-shift corrected p-value: "
            f"{temporal['level_shift']['adjusted_p_value']:.4f}."
        )

    if temporal["volatility"]["signal"] > 0:
        reasons.append(
            "Strongest temporal dispersion ratio: "
            f"{temporal['volatility']['dispersion_ratio']:.2f}."
        )

        reasons.append(
            "Volatility-shift corrected p-value: "
            f"{temporal['volatility']['adjusted_p_value']:.4f}."
        )

    return {
        "score": round(final_score, 2),
        "components": {
            "semantic_fit": round(semantic_fit, 2),
            "readability": round(readability, 2),
            "sample_support": round(support, 2),
            "data_quality": round(quality, 2),
            "signal": round(signal, 2),
            "visualization_quality": round(visualization_quality, 2),
        },
        "statistics": {
            # Preserve these existing fields for
            # compatibility with the frontend.
            "pearson": round(temporal["pearson"], 4),
            "spearman": round(temporal["spearman"], 4),
            "direction": (temporal["direction"]),
            "trend_p_value": round(temporal["trend_p_value"], 6),
            "trend_reliability": round(temporal["trend_reliability"], 4),
            "raw_linear_trend_signal": round(temporal["raw_linear_trend_signal"], 2),
            "time_points": (unique_time_points),
            "temporal_span": round(temporal_span, 2),
            # Datetimes are measured in days; other time columns in their own
            # units (a year column in years, an index in steps).
            "time_unit": "days" if x_type == "datetime" else None,
            # Existing raw_signal concept now
            # represents the strongest temporal
            # pattern before support adjustment.
            "raw_signal": round(
                max(
                    temporal["raw_trend_signal"],
                    temporal["raw_seasonality_signal"],
                    temporal["raw_level_shift_signal"],
                    temporal["raw_volatility_shift_signal"],
                ),
                2,
            ),
            # New temporal intelligence.
            "dominant_pattern": (temporal["dominant_pattern"]),
            "trend_signal": round(temporal["trend_signal"], 2),
            "seasonality_signal": round(temporal["seasonality_signal"], 2),
            "level_shift_signal": round(temporal["level_shift_signal"], 2),
            "volatility_shift_signal": round(temporal["volatility_shift_signal"], 2),
            "seasonal_peak_power_ratio": round(
                temporal["seasonality"]["peak_power_ratio"], 4
            ),
            "seasonal_autocorrelation": round(
                temporal["seasonality"]["autocorrelation"], 4
            ),
            "seasonal_period_observations": round(
                temporal["seasonality"]["period_observations"], 2
            ),
            "seasonal_period_temporal_units": round(
                temporal["seasonality"]["period_temporal_units"], 2
            ),
            "level_shift_effect_size": round(temporal["level_shift"]["effect_size"], 4),
            "level_shift_split_fraction": round(
                temporal["level_shift"]["split_fraction"], 2
            ),
            "level_shift_reliability": round(temporal["level_shift"]["reliability"], 4),
            "level_shift_adjusted_p_value": round(
                temporal["level_shift"]["adjusted_p_value"], 6
            ),
            "volatility_dispersion_ratio": round(
                temporal["volatility"]["dispersion_ratio"], 4
            ),
            "volatility_split_fraction": round(
                temporal["volatility"]["split_fraction"], 2
            ),
            "volatility_raw_signal": round(temporal["volatility"]["raw_signal"], 2),
            "volatility_reliability": round(temporal["volatility"]["reliability"], 4),
            "volatility_adjusted_p_value": round(
                temporal["volatility"]["adjusted_p_value"], 6
            ),
            # For the takeaway: where each shift starts, on the x axis, and
            # which way it goes. Scores do not use them.
            "level_shift_step": _significant(temporal["level_shift"]["step"]),
            "level_shift_before_mean": _significant(
                temporal["level_shift"]["before_mean"]
            ),
            "level_shift_after_mean": _significant(
                temporal["level_shift"]["after_mean"]
            ),
            "level_shift_from": _time_label(
                clean,
                trend_data,
                x,
                x_type,
                temporal["level_shift"]["split_index"],
                zone,
            ),
            "volatility_from": _time_label(
                clean,
                trend_data,
                x,
                x_type,
                temporal["volatility"]["split_index"],
                zone,
            ),
            "volatility_direction": _volatility_direction(temporal["volatility"]),
            **_trend_ends(clean, trend_data, x, y, x_type, zone),
        },
        "reasons": (reasons),
    }
