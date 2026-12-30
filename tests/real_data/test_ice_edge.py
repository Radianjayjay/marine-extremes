"""Effect of a time-varying sea-ice mask on a 4 × 12 Arctic window."""

import pytest
import xarray as xr

import marine_extremes as mx

pytestmark = [pytest.mark.l3, pytest.mark.integration]


def test_real_oisst_arctic_ice_edge_box(oisst_path) -> None:
    with xr.open_dataset(oisst_path) as ds:
        box = ds.isel(zlev=0, lat=slice(168, 172), lon=slice(0, 12))
        sst, ice = box.sst.load(), box.ice.load()

    mask = mx.build_mask(aux=ice, aux_max=0.15, aux_nan_as_valid=True, scope="step")
    options = dict(
        event="both",
        baseline=("1982-01-01", "2011-12-31"),
        compat="m_mhw",
        return_clim=False,
        return_intensity_ts=False,
        return_daily_category_ts=False,
    )
    with mx.detect(sst, **options) as raw, mx.detect(sst, mask=mask, **options) as masked:
        assert len(masked.events) < len(raw.events)
        assert masked.events.summary()["by_event_type"]["low"] < raw.events.summary()["by_event_type"]["low"]
