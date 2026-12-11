"""
test_close_files.py
Tests that closing a model Dataset closes the files opened to build it.

Readers build a new Dataset from each opened file and merge the results, which
drops xarray's link to the files. Without that link, the files are only closed
when the garbage collector frees them, on whatever thread it runs.
"""

from __future__ import annotations

import gc
import pathlib

import numpy as np
import pytest
import xarray as xr
from xarray.backends.file_manager import FILE_CACHE

import pyTMD.io.ATLAS as ATLAS
import pyTMD.io.FES as FES
import pyTMD.io.GOT as GOT
import pyTMD.io.model
from pyTMD.io.dataset import close_with

NX, NY = 6, 5


@pytest.fixture(autouse=True)
def no_gc():
    """Keep the garbage collector from closing files during a test"""
    gc.collect()
    gc.disable()
    yield
    gc.enable()


def _write(ds: xr.Dataset, path: pathlib.Path) -> None:
    """Write NETCDF3 with scipy, so no HDF5 writer is needed"""
    ds.to_netcdf(path, engine="scipy", format="NETCDF3_CLASSIC")


def _open_files(directory: pathlib.Path) -> list[str]:
    """Files under ``directory`` that xarray holds open"""
    return [str(k) for k in FILE_CACHE if str(directory) in str(k)]


def _write_atlas(directory: pathlib.Path) -> tuple[pathlib.Path, list]:
    """Write a tiny ATLAS-netcdf grid file and two elevation constituents"""
    lon = np.linspace(140.0, 145.0, NX)
    lat = np.linspace(-20.0, -16.0, NY)
    depth = np.full((NX, NY), 100.0)
    grid = xr.Dataset(
        {
            "hz": (("nx", "ny"), depth),
            "lon_z": ("nx", lon),
            "lat_z": ("ny", lat),
        }
    )
    grid_file = directory / "grid_test.nc"
    _write(grid, grid_file)
    model_files = []
    for con in ("m2", "s2"):
        ds = xr.Dataset(
            {
                "con": ("nc", np.array(list(con.ljust(4)), dtype="S1")),
                "hRe": (("nx", "ny"), np.ones((NX, NY))),
                "hIm": (("nx", "ny"), np.zeros((NX, NY))),
                "lon_z": ("nx", lon),
                "lat_z": ("ny", lat),
            }
        )
        ds["hRe"].attrs["units"] = "mm"
        ds["hIm"].attrs["units"] = "mm"
        model_file = directory / f"h_{con}_test.nc"
        _write(ds, model_file)
        model_files.append(model_file)
    return grid_file, model_files


def _write_fes(directory: pathlib.Path) -> list:
    """Write two tiny FES2014/2022-shaped elevation constituents"""
    model_files = []
    for con in ("m2", "s2"):
        ds = xr.Dataset(
            {
                "amplitude": (("lat", "lon"), np.ones((NY, NX))),
                "phase": (("lat", "lon"), np.zeros((NY, NX))),
            },
            coords={
                "lon": np.linspace(0.0, 5.0, NX),
                "lat": np.linspace(-5.0, -1.0, NY),
            },
        )
        ds["amplitude"].attrs["units"] = "cm"
        model_file = directory / f"{con}.nc"
        _write(ds, model_file)
        model_files.append(model_file)
    return model_files


def _write_got(directory: pathlib.Path) -> list:
    """Write two tiny GOT-netcdf elevation constituents"""
    model_files = []
    for con in ("m2", "s2"):
        ds = xr.Dataset(
            {
                "amplitude": (("lat", "lon"), np.ones((NY, NX))),
                "phase": (("lat", "lon"), np.zeros((NY, NX))),
                "longitude": ("lon", np.linspace(0.0, 5.0, NX)),
                "latitude": ("lat", np.linspace(-5.0, -1.0, NY)),
            },
            attrs={"Constituent": con.upper()},
        )
        ds["amplitude"].attrs["units"] = "cm"
        model_file = directory / f"{con}.nc"
        _write(ds, model_file)
        model_files.append(model_file)
    return model_files


# Lazy (dask) data keeps a reference to each file until the Dataset is closed


def test_atlas_dataset_closes_its_files(tmp_path):
    grid_file, model_files = _write_atlas(tmp_path)
    ds = ATLAS.open_dataset(model_files, grid_file, group="z", chunks="auto")
    ds.close()
    assert _open_files(tmp_path) == []


def test_fes_mfdataset_closes_its_files(tmp_path):
    model_files = _write_fes(tmp_path)
    ds = FES.open_mfdataset(model_files, format="netcdf", chunks="auto")
    ds.close()
    assert _open_files(tmp_path) == []


def test_got_mfdataset_closes_its_files(tmp_path):
    model_files = _write_got(tmp_path)
    ds = GOT.open_mfdataset(model_files, format="netcdf", chunks="auto")
    ds.close()
    assert _open_files(tmp_path) == []


def test_model_dataset_closes_its_files(tmp_path):
    # The default unit conversion returns a new Dataset, so the model has to
    # carry the files over to it
    model_files = _write_fes(tmp_path)
    m = pyTMD.io.model().from_dict(
        {
            "name": "FES-test",
            "format": "FES-netcdf",
            "compressed": False,
            "z": {"model_file": [str(f) for f in model_files], "units": "cm"},
        }
    )
    ds = m.open_dataset(group="z", chunks="auto")
    assert ds["m2"].attrs["units"] == "meter"
    ds.close()
    assert _open_files(tmp_path) == []


def test_context_manager_closes_the_files(tmp_path):
    model_files = _write_fes(tmp_path)
    with FES.open_mfdataset(model_files, format="netcdf", chunks="auto") as ds:
        cropped = ds.tmd.crop([1.0, 3.0, -4.0, -2.0], buffer=0).load()
    assert _open_files(tmp_path) == []
    assert cropped["m2"].notnull().all()


def test_close_with_closes_every_source_once():
    calls = []

    class Source:
        def __init__(self, name):
            self.name = name

        def close(self):
            calls.append(self.name)

    ds = xr.Dataset({"a": ("x", [1.0])})
    assert close_with(ds, Source("a"), Source("b")) is ds
    ds.close()
    assert calls == ["a", "b"]
