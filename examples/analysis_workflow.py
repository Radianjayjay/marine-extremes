"""Run a synthetic two-variable analysis. Pass --plot to display one cell."""

import sys

import numpy as np
import pandas as pd
import xarray as xr

import marine_extremes as mx


def main():
    time = pd.date_range("2000-01-01", "2004-12-31")
    coords = {"time": time, "lat": ("ncells", [32.0, 33.0]), "lon": ("ncells", [179.0, -179.0])}
    rng = np.random.default_rng(19)
    cycle = np.sin(2 * np.pi * time.day_of_year.to_numpy()[:, None] / 365.25)
    temp = xr.DataArray(18 + 4 * cycle + rng.normal(0, 0.3, (len(time), 2)), dims=("time", "ncells"), coords=coords)
    oxygen = xr.DataArray(7 - cycle + rng.normal(0, 0.2, temp.shape), dims=temp.dims, coords=coords)
    temp[-20:-10, 0] += 3
    oxygen[-18:-8, 0] -= 2

    def detect(data, direction):
        fit = mx.fit_seasonal(data, period=("2000-01-01", "2003-12-31"))
        return mx.detect(
            data,
            baseline=mx.ExternalClimatology.from_dataset(fit),
            event=direction,
            detect_period=("2004-01-01", "2004-12-31"),
            return_diagnostics=True,
        )

    hot = detect(temp, "high")
    low = detect(oxygen, "low")
    joint = mx.compound_events(hot, low, lag=2)
    print(hot.events.sel(lat=32, lon=179))
    print(joint[["n_overlap", "n_joint_valid"]])
    if "--plot" in sys.argv:
        mx.plot_diagnostics(hot, ncells=0)
        import matplotlib.pyplot as plt

        plt.show()


if __name__ == "__main__":
    main()
