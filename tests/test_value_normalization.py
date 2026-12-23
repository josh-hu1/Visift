import gc
import tracemalloc

import pandas as pd

from visift.value_normalization import (
    clock_only_mask,
    coerce_numeric_or_boolean,
    is_boolean_like_series,
)


def test_yes_no_text_is_boolean_like_and_coerces_to_0_1():
    series = pd.Series(["yes", "no", "Yes", "NO", None])
    assert is_boolean_like_series(series)
    assert coerce_numeric_or_boolean(series).dropna().tolist() == [1, 0, 1, 0]


def test_numeric_strings_coerce_to_numbers():
    series = pd.Series(["1.5", "2", "x"])
    coerced = coerce_numeric_or_boolean(series)
    assert coerced.iloc[:2].tolist() == [1.5, 2.0]
    assert pd.isna(coerced.iloc[2])


def test_checking_text_for_times_leaves_no_copy_of_it_in_memory():
    # On pandas 2 a converted copy stayed until the garbage collector ran, which
    # added up to 200 MiB while 50 large text columns were profiled.
    series = pd.Series(["alpha", "beta", None, "gamma"] * 10_000)
    clock_only_mask(series)  # imports and caches
    gc.collect()
    gc.disable()
    tracemalloc.start()
    try:
        clock_only_mask(series)
        left, _ = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
        gc.enable()

    assert left < 100_000
