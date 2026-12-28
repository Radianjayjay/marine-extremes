"""Lazy multi-file backend array and bounded netCDF slice reads."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr
from xarray.backends import BackendArray
from xarray.core import indexing as xr_indexing

from marine_extremes.inputs.cf_packed import _NETCDF_LOCK, _decode_netcdf, _netcdf4_module, _open_netcdf


def _read_direct_netcdf_slice(path, name, key, decode, mode):
    """Worker-only basic hyperslab read, using the same CF decoder on just this variable."""
    netcdf4 = _netcdf4_module()
    if netcdf4 is None:
        from marine_extremes import streaming  # the facade owns the ``_read_netcdf_slice`` test seam

        return streaming._read_netcdf_slice(path, name, key, decode, mode)
    with _NETCDF_LOCK, netcdf4.Dataset(str(path), "r") as nc:
        var = nc.variables[name]
        var.set_auto_maskandscale(False)
        values = np.asarray(var[key])
        if not decode or mode == "netcdf":
            return values
        # Packing and fill codes may differ between files. Decode before promotion
        # to the manifest dtype, exactly as for a lazy xarray file read.
        attrs = {k: var.getncattr(k) for k in var.ncattrs()}
        raw = xr.Variable(var.dimensions, values, attrs=attrs)
    return np.asarray(_decode_netcdf(xr.Dataset({name: raw}))[name].values)

def _read_netcdf_slice(path: str | Path, name: str, key: tuple[Any, ...], decode: bool, mode: str) -> np.ndarray:
    netcdf4 = _netcdf4_module()
    if mode == "netcdf" and netcdf4 is not None:
        try:
            with _NETCDF_LOCK, netcdf4.Dataset(str(path), "r") as nc:
                var = nc.variables[name]
                # Plain variables have no declared missing values. Ignore implicit NetCDF fills.
                var.set_auto_maskandscale(False)
                return np.asarray(var[key])
        except OSError:
            raise
        except Exception:
            pass  # Release the non-reentrant lock before xarray acquires it.

    with _open_netcdf(path, decode) as ds:
        var = ds[name]
        return np.asarray(var.isel(dict(zip(var.dims, key, strict=True))).values)

class _LazyMultiFileArray(BackendArray):
    """BackendArray reading only files intersecting the requested time selection."""

    def __init__(
        self,
        paths: tuple[Path, ...],
        time_cum_offsets: np.ndarray,
        variable_name: str,
        shape: tuple[int, ...],
        dtype: Any,
        *,
        time_axis: int | None,
        time_dim: str,
        mask_and_scale: bool,
        file_modes: tuple[str, ...] | None = None,
    ) -> None:
        self.paths = tuple(Path(p) for p in paths)
        self.time_cum_offsets = np.asarray(time_cum_offsets, dtype=np.int64)
        self.variable_name = variable_name
        self.time_dim = str(time_dim)
        self.mask_and_scale = bool(mask_and_scale)
        self.shape = tuple(int(s) for s in shape)
        self.dtype = np.dtype(dtype)
        self._time_axis = time_axis
        self._file_modes = tuple(file_modes) if file_modes is not None else tuple(
            "netcdf" for _ in self.paths
        )

    def _coerce(self, data: Any) -> np.ndarray:
        arr = np.asarray(data)
        if arr.dtype != self.dtype:
            arr = arr.astype(self.dtype, copy=False)
        return arr

    def _mode(self, file_i: int) -> str:
        if file_i < len(self._file_modes):
            return self._file_modes[file_i]
        return self._file_modes[-1] if self._file_modes else "netcdf"

    def _read_file_raw(self, path: Path, key: tuple[Any, ...], file_i: int) -> np.ndarray:
        from marine_extremes import streaming  # the facade owns the ``_read_netcdf_slice`` test seam

        return self._coerce(
            streaming._read_netcdf_slice(path, self.variable_name, key, self.mask_and_scale, self._mode(file_i))
        )

    def _read_file_indexed(self, path: Path, key: tuple[Any, ...], file_i: int) -> np.ndarray:
        # xarray sorts outer indexers. Split wrapped longitudes at the gap between runs.
        for axis, index in enumerate(key):
            if isinstance(index, np.ndarray):
                gaps = np.flatnonzero(np.diff(index) != 1)
                if len(gaps) == 1:
                    out_axis = sum(not isinstance(k, int) for k in key[:axis])
                    return np.concatenate([
                        self._read_file_indexed(path, (*key[:axis], slice(run[0], run[-1] + 1), *key[axis + 1:]), file_i)
                        for run in np.split(index, gaps + 1)
                    ], axis=out_axis)
        return self._read_file_raw(path, key, file_i)

    def __getitem__(self, key: Any) -> Any:
        return xr_indexing.explicit_indexing_adapter(
            key, self.shape, xr_indexing.IndexingSupport.OUTER, self._getitem
        )

    @staticmethod
    def _normalize_key(key: tuple[Any, ...], shape: tuple[int, ...]) -> tuple[Any, ...]:
        out: list[Any] = []
        for k, n in zip(key, shape, strict=True):
            if isinstance(k, (int, np.integer)):
                idx = int(k)
                if idx < 0:
                    idx += n
                if idx < 0 or idx >= n:
                    raise IndexError(f"index {k} is out of bounds for axis with size {n}")
                out.append(idx)
            elif isinstance(k, slice):
                start, stop, step = k.indices(n)
                out.append(slice(start, stop, step))
            else:
                arr = np.asarray(k)
                if arr.dtype.kind == "b":
                    if arr.shape != (n,):
                        raise IndexError(f"Boolean indexer shape {arr.shape} does not match axis size {n}")
                    arr = np.flatnonzero(arr)
                if arr.ndim != 1:
                    raise IndexError(f"Unsupported fancy indexer shape {arr.shape}")
                arr = arr.astype(np.int64, copy=False)
                if arr.size:
                    arr = np.where(arr < 0, arr + n, arr)
                    if bool(np.any((arr < 0) | (arr >= n))):
                        raise IndexError(f"index is out of bounds for axis with size {n}")
                out.append(arr)
        return tuple(out)

    @staticmethod
    def _shape_for_key(key: tuple[Any, ...]) -> tuple[int, ...]:
        dims = []
        for k in key:
            if isinstance(k, slice):
                dims.append(len(range(k.start, k.stop, k.step)))
            elif not isinstance(k, (int, np.integer)):
                dims.append(int(np.asarray(k).size))
        return tuple(dims)

    def _getitem(self, key: tuple[Any, ...]) -> np.ndarray:
        if len(key) != len(self.shape):
            raise IndexError(f"Expected {len(self.shape)} indices, got {len(key)}")
        norm = self._normalize_key(key, self.shape)
        out_shape = self._shape_for_key(norm)
        if 0 in out_shape:
            return np.empty(out_shape, dtype=self.dtype)
        if self._time_axis is None:
            return self._read_file_indexed(self.paths[0], norm, 0)
        ax = self._time_axis
        tk = norm[ax]
        if isinstance(tk, (int, np.integer)):
            file_i = int(np.searchsorted(self.time_cum_offsets, int(tk), side="right") - 1)
            file_i = max(0, min(file_i, len(self.paths) - 1))
            local_key = list(norm)
            local_key[ax] = int(tk) - int(self.time_cum_offsets[file_i])
            return self._read_file_indexed(self.paths[file_i], tuple(local_key), file_i)
        result_ax = sum(1 for i in range(ax) if not isinstance(norm[i], (int, np.integer)))
        if isinstance(tk, np.ndarray):
            uniq = np.unique(tk)
            file_ids = np.searchsorted(self.time_cum_offsets, uniq, side="right") - 1
            file_ids = np.clip(file_ids, 0, len(self.paths) - 1)
            parts: list[np.ndarray] = []
            cursor = 0
            while cursor < uniq.size:
                file_i = int(file_ids[cursor])
                end = cursor + 1
                while end < uniq.size and int(file_ids[end]) == file_i:
                    end += 1
                local_idx = uniq[cursor:end] - int(self.time_cum_offsets[file_i])
                local_lo = int(local_idx[0])
                local_hi = int(local_idx[-1]) + 1
                local_key = list(norm)
                local_key[ax] = slice(local_lo, local_hi, 1)
                block = self._read_file_indexed(self.paths[file_i], tuple(local_key), file_i)
                parts.append(np.take(block, local_idx - local_lo, axis=result_ax))
                cursor = end
            if not parts:
                return np.empty(out_shape, dtype=self.dtype)
            unique_values = parts[0] if len(parts) == 1 else np.concatenate(parts, axis=result_ax)
            if np.array_equal(tk, uniq):
                return self._coerce(unique_values)
            order = np.searchsorted(uniq, tk)
            return self._coerce(np.take(unique_values, order, axis=result_ax))
        start, stop, step = tk.start, tk.stop, tk.step
        if step < 0:
            asc_key = list(norm)
            asc_key[ax] = slice(stop + 1, start + 1, 1)
            arr = self._getitem(tuple(asc_key))
            slicer: list[Any] = [slice(None)] * arr.ndim
            slicer[result_ax] = slice(None, None, step)
            return np.ascontiguousarray(arr[tuple(slicer)])
        if start >= stop:
            return np.empty(out_shape, dtype=self.dtype)
        first_file = int(np.searchsorted(self.time_cum_offsets, start, side="right") - 1)
        last_file = int(np.searchsorted(self.time_cum_offsets, stop - 1, side="right") - 1)
        first_file = max(0, first_file)
        last_file = min(len(self.paths) - 1, last_file)
        parts = []
        for file_i in range(first_file, last_file + 1):
            f0 = int(self.time_cum_offsets[file_i])
            f1 = int(self.time_cum_offsets[file_i + 1])
            g0 = max(start, f0)
            g1 = min(stop, f1)
            if g0 >= g1:
                continue
            first = g0 + ((start - g0) % step)
            if first >= g1:
                continue
            count = (g1 - 1 - first) // step + 1
            local_start = first - f0
            local_stop = local_start + (count - 1) * step + 1
            local_key = list(norm)
            local_key[ax] = slice(local_start, local_stop, step)
            parts.append(self._read_file_indexed(self.paths[file_i], tuple(local_key), file_i))
        if not parts:
            return np.empty(out_shape, dtype=self.dtype)
        result = parts[0] if len(parts) == 1 else np.concatenate(parts, axis=result_ax)
        return self._coerce(result)
