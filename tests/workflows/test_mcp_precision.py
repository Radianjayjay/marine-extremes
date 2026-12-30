from __future__ import annotations

import xarray as xr

from tests.support.synthetic import make_sst_sic_grid


def test_events_dtype_reaches_parquet_schema(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from marine_extremes.mcp_server import detect_extremes

    sst_da, _ = make_sst_sic_grid(start="2001-01-01", end="2005-12-31", n_lat=6, n_lon=4, seed=71)
    sst_nc = tmp_path / "sst_r3.nc"
    xr.Dataset({"sst": sst_da}).to_netcdf(sst_nc)
    # P2 #7: MCP detect_extremes exposes events_dtype='float32'
    mcp_pq = tmp_path / "mcp_f32.parquet"
    mcp_res = detect_extremes(
        str(sst_nc), var="sst", event="both", out=str(mcp_pq), events_dtype="float32"
    )
    assert mcp_res["metadata"]["events_dtype"] == "float32"
    assert pq.ParquetFile(mcp_pq).schema_arrow.field("int_max").type == pa.float32()
