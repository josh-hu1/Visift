import gc
import tracemalloc

import pandas as pd
import pytest

from visift import value_normalization
from visift.value_normalization import (
    clock_only_mask,
    coerce_numeric_or_boolean,
    distinct_count,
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


TEXTS = [f"note {i} 😀" for i in range(100)]


@pytest.mark.parametrize(
    "values",
    [
        TEXTS,
        TEXTS * 2,
        [*TEXTS, "note 1 😀", "", "", None, float("nan"), " ", "note 1"],
        ["Zürich", "Bern", None] * 50,
        [*TEXTS, "\ud83d", "\ud83d", "\ude00"],  # halves of an emoji
        [1, True, "1", 1.0, "a", None] * 20,
        [None] * 50,
    ],
    ids=["each once", "each twice", "a few twice", "a few", "halves", "mix", "none"],
)
@pytest.mark.parametrize("hashes", ["as they are", "nearly all the same"])
def test_long_text_is_counted_without_a_mistake(values, hashes, monkeypatch):
    # pandas 3 keeps only whole characters in its own type for text.
    series = pd.Series(values, dtype=object if "\ude00" in values else None)
    if hashes == "nearly all the same":
        monkeypatch.setattr(value_normalization, "hash", len, raising=False)
    monkeypatch.setattr(value_normalization, "PART_BYTES", 1)
    assert distinct_count(series) == len(set(series.dropna()))


@pytest.mark.parametrize("times", [1, 10])
def test_counting_distinct_long_texts_does_not_copy_them(times):
    # pandas 3 copies them in PyArrow's memory, and pandas 2 adds their UTF-8 to each.
    pa = pytest.importorskip("pyarrow")
    count = 5_000 // times
    values = [f"{i % count} " + "Lovely flat 😀 " * 300 for i in range(5_000)]
    size = sum(len(text.encode()) for text in values)
    texts = pd.Series(values)
    del values
    whole_pool = pa.default_memory_pool()
    pool = pa.proxy_memory_pool(whole_pool)
    pa.set_memory_pool(pool)
    tracemalloc.start()
    try:
        assert distinct_count(texts) == count
        peak = tracemalloc.get_traced_memory()[1] + pool.max_memory()
    finally:
        tracemalloc.stop()
        pa.set_memory_pool(whole_pool)

    assert peak < size / 2
