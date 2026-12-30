"""One South China Sea window, split only in time, through all I/O strategies."""

import pytest
import xarray as xr

import marine_extremes as mx
from tests.support.comparison import assert_result_equal

pytestmark = [pytest.mark.l3, pytest.mark.integration]


@pytest.fixture(scope="module")
def oisst_years(oisst_path, tmp_path_factory):
    with xr.open_dataset(oisst_path) as ds:
        sst = ds.sst.sel(time=slice("2000", "2003"), lat=slice(20, 23), lon=slice(113, 116)).load()
    assert sst.shape == (1461, 1, 4, 4)
    folder = tmp_path_factory.mktemp("oisst")
    paths = []
    for year in range(2000, 2004):
        path = folder / f"{year}.nc"
        sst.sel(time=str(year)).to_netcdf(path)
        paths.append(path)

    options = dict(
        event="both",
        baseline=mx.FixedBaseline("2000-01-01", "2002-12-31"),
        detect_period=("2003-01-01", "2003-12-31"),
        working_dtype="float32",
        return_diagnostics=True,
    )
    with mx.detect(sst, io_strategy="tile", **options) as reference:
        assert set(reference.events.to_pandas().event_type) == {"high", "low"}
        assert reference.valid_ts is not None and reference.clim is not None
        yield paths, options, reference


@pytest.mark.parametrize("strategy", ["tile", "preread", "transpose_spool"])
@pytest.mark.parametrize("order", [(0, 1, 2, 3), (3, 2, 1, 0), (2, 0, 3, 1)], ids=["forward", "reverse", "shuffled"])
def test_annual_files_match_in_memory(oisst_years, strategy, order):
    paths, options, reference = oisst_years
    with mx.detect([paths[i] for i in order], var="sst", io_strategy=strategy, **options) as actual:
        assert_result_equal(actual, reference, strict=True)
