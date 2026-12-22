import numpy as np
import xarray as xr
import rioxarray as rxr

from pathlib import Path

from model_train import aligned_probabilities
from auto_sample import mangrove_code_of
from ml_config import AOI, Config


def predict_block_probabilities(
    feature_block: np.ndarray, 
    estimator,
    n_classes: int,
    batch_size: int = 1_000_000
) -> np.ndarray:
    """Class probabilities for one (rows, columns, n_features) block -> (rows, columns, n_classes);
    NaN where any feature is NaN."""
    block_shape = feature_block.shape[:2]
    flat_features = feature_block.reshape(-1, feature_block.shape[-1])
    valid_indices = np.flatnonzero(np.isfinite(flat_features).all(axis=1))
    flat_probabilities = np.full((flat_features.shape[0], n_classes), np.nan, dtype="float32")
    for start in range(0, valid_indices.size, batch_size):
        batch_indices = valid_indices[start:start + batch_size]
        flat_probabilities[batch_indices] = aligned_probabilities(
            estimator, flat_features[batch_indices], n_classes)
    return flat_probabilities.reshape(*block_shape, n_classes)


def predict_probability_cube(estimator, features: xr.DataArray, feature_cols: list[str],
                             n_classes: int) -> xr.DataArray:
    """(class, y, x) class-probability cube; lazy if `features` is dask-backed."""
    selected_features = features.sel(band=feature_cols)
    if selected_features.chunks is not None:
        selected_features = selected_features.chunk({"band": -1})
    cube = xr.apply_ufunc(
        predict_block_probabilities, selected_features,
        kwargs={"estimator": estimator, "n_classes": n_classes},
        input_core_dims=[["band"]], output_core_dims=[["class"]], dask="parallelized",
        output_dtypes=[np.float32], dask_gufunc_kwargs={"output_sizes": {"class": n_classes}})
    return (cube.assign_coords({"class": np.arange(n_classes)}).transpose("class", "y", "x")
            .rename("class_probability").rio.write_crs(features.rio.crs))


def predict_probability_raster(estimator, features: xr.DataArray, feature_cols: list[str]) -> xr.DataArray:
    """Mangrove probability map (y, x), NaN where any feature is missing.
    If `features` is dask-backed, the result is lazy and evaluated block by block when written."""

    selected_features = features.sel(band=feature_cols)
    if selected_features.chunks is not None:
        selected_features = selected_features.chunk({'band': -1})

    probability = xr.apply_ufunc(
        predict_block_probabilities, selected_features, kwargs={'estimator': estimator},
        input_core_dims=[['band']], dask='parallelized', output_dtypes=[np.float32]
    )

    return probability.rename('mangrove_probability').rio.write_crs(features.rio.crs)


def write_maps(probability_cube: xr.DataArray, threshold: float, output_path_stem: Path,
               config: Config) -> None:
    """Write `<stem>_probability.tif` (mangrove probability) and `<stem>_class.tif` (predicted
    class code). With more than two classes also `<stem>_class_probabilities.tif` (one band per
    class, in code order)."""
    n_classes, mangrove_code = probability_cube.sizes["class"], mangrove_code_of(config)
    if n_classes > 2:  # write once, then derive the maps from the file (lazy cubes run only once)
        cube_path = f"{output_path_stem}_class_probabilities.tif"
        probability_cube.rename({"class": "band"}).assign_coords(band=np.arange(1, n_classes + 1)) \
            .rio.write_nodata(np.nan).rio.to_raster(cube_path, compress="deflate", tiled=True)
        probability_cube = (rxr.open_rasterio(cube_path, masked=True, chunks=True)
                            .rename({"band": "class"}).assign_coords({"class": np.arange(n_classes)}))
    mangrove_probability = probability_cube.sel({"class": mangrove_code}, drop=True)
    mangrove_probability.encoding = {}  # drop the _FillValue left by reading the cube back masked
    mangrove_probability.rio.write_nodata(np.nan).rio.to_raster(
        f"{output_path_stem}_probability.tif", compress="deflate", tiled=True)
    other_probabilities = probability_cube.where(probability_cube["class"] != mangrove_code, -1.0)
    most_likely_other = other_probabilities.fillna(-1.0).argmax("class")
    predicted = (xr.where(mangrove_probability >= threshold, mangrove_code, most_likely_other)
                 .where(mangrove_probability.notnull()).astype("float32"))
    predicted.rio.write_nodata(np.nan).rio.to_raster(
        f"{output_path_stem}_class.tif", compress="deflate", tiled=True)


def write_maps_deprecated(probability_raster: xr.DataArray, threshold: float, output_path_stem: Path) -> None:
    """Write `<stem>_probability.tif` and the thresholded `<stem>_class.tif`."""
    probability_path = f'{output_path_stem}_probability.tif'
    probability_raster.rio.write_nodata(np.nan).rio.to_raster(
        probability_path, compress='deflate', tiled=True
    )

    # Derive the class map from the file just written, so a lazy prediction is computed only once
    written = rxr.open_rasterio(probability_path, masked=True, chunks=True).squeeze('band', drop=True)
    class_raster = xr.where(written >= threshold, 1, 0).where(written.notnull()).astype('float32')
    class_raster.rio.write_nodata(np.nan).rio.write_crs(probability_raster.rio.crs).rio.to_raster(
        f'{output_path_stem}_class.tif', compress='deflate', tiled=True
    )