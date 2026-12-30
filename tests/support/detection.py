import marine_extremes as mx


def _detect(*args, **kwargs):
    # The independent Python oracle runs in float64 and asserts 1e-8..1e-12 parity.
    kwargs.setdefault("working_dtype", "float64")
    return mx.detect(*args, **kwargs)
