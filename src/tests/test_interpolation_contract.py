import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
import xarray as xr

import sax


def test_grid_interpolation_and_boundary_clamping() -> None:
    grid = sax.to_xarray(
        pd.DataFrame({"x": [0.0, 1.0, 2.0], "y": [0.0, 2.0, 4.0]}), target_names=["y"]
    )
    evaluate = jax.jit(lambda x: sax.interpolate_xarray(grid, x=x)["y"])
    np.testing.assert_allclose(
        evaluate(jnp.array([-0.5, 0.5, 1.5, 3.0])), [0.0, 1.0, 3.0, 4.0]
    )
    np.testing.assert_allclose(jax.grad(lambda x: evaluate(x).sum())(0.5), 2.0)


def test_sweep_coordinates_must_form_a_complete_grid() -> None:
    frame = pd.DataFrame(
        {
            "wl": [1.5, 1.6, 1.6, 1.5],
            "width": [0.4, 0.5, 0.4, 0.5],
            "amp": [0.1, 0.3, 0.2, 0.9],
            "phi": [1.0, 3.0, 2.0, 9.0],
        }
    )
    grid = sax.to_xarray(frame)
    np.testing.assert_allclose(grid.sel(wl=1.5, width=0.5), [0.9, 9.0])
    # There are still four rows, but the (1.5, 0.5) measurement is missing.
    frame.loc[3, "width"] = 0.4
    with pytest.raises(ValueError, match="duplicate"):
        sax.to_xarray(frame)
    with pytest.raises(ValueError, match="incomplete"):
        sax.to_xarray(frame.iloc[:-1])


def test_descending_wavelength_grid() -> None:
    grid = xr.DataArray(
        [[0.8], [0.2], [0.1]],
        coords={"wl": [1.7, 1.55, 1.5], "targets": np.array(["amp"], dtype=object)},
    )
    evaluate = jax.jit(lambda wl: sax.interpolate_xarray(grid, wl=wl)["amp"])
    np.testing.assert_allclose(
        evaluate(jnp.array([1.4, 1.525, 1.55, 1.6, 1.8])),
        [0.1, 0.15, 0.2, 0.4, 0.8],
        atol=1e-6,
    )
    np.testing.assert_allclose(jax.grad(evaluate)(1.6), 4.0, atol=1e-6)


def test_string_coordinates_from_xarray() -> None:
    grid = xr.DataArray(
        [[[1.0], [3.0]], [[2.0], [7.0]]],
        coords={"port": ["in", "out"], "x": [0.0, 1.0], "targets": ["gain"]},
    )
    result = sax.interpolate_xarray(grid, port="out", x=jnp.array([0.0, 0.5]))
    np.testing.assert_allclose(result["gain"], [2.0, 4.5])


@pytest.mark.parametrize("name", ["port", "targets"])
def test_duplicate_string_coordinates(name: str) -> None:
    coords = {"port": ["in", "out"], "wl": [1.5, 1.6], "targets": ["amp", "phi"]}
    coords[name] = ["A", "A"]
    grid = xr.DataArray(np.arange(8.0).reshape(2, 2, 2), coords=coords)
    with pytest.raises(ValueError, match=rf"{name}.*unique"):
        sax.interpolate_xarray(grid, wl=jnp.array(1.5))


@pytest.mark.parametrize("wl", [[1.5, 1.55, 1.5], [1.5, 1.5, 1.6]])
def test_ambiguous_coordinates(wl: list[float]) -> None:
    grid = xr.DataArray(
        [[0.1], [0.2], [0.8]],
        coords={"wl": wl, "targets": np.array(["amp"], dtype=object)},
    )
    with pytest.raises(ValueError, match=r"wl.*monotonic"):
        sax.interpolate_xarray(grid, wl=jnp.array([1.53]))
