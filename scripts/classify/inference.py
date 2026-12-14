import numpy as np
import xarray as xr
import rioxarray as rxr

from pathlib import Path


def predict_block_probabilities(feature_block: np.ndarray, estimator) -> np.ndarray:
    """Mangrove probability for one (rows, columns, n_features) block; NaN where any feature is Nan."""

    block_shape = feature_block.shape[:2]
    flat_features = feature_block.reshape(-1, feature_block.shape[-1])
    is_valid = np.isfinite(flat_features).all(axis=1)
    flat_probabilities = np.full(flat_features.shape[0], np.nan, dtype='float32')
    if is_valid.any():
        flat_probabilities[is_valid] = estimator.predict_proba(flat_features[is_valid])[:, 1] 
    return flat_probabilities.reshape(block_shape)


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


def predict_probability_raster_deprecated(estimator, features: xr.DataArray, feature_cols: list[str], batch_size: int = 100_000) -> xr.DataArray:
    """Mangrove probability map (y, x), NaN where any feature is missing."""

    feature_array = features.sel(band=feature_cols).transpose('y', 'x', 'band').values
    n_rows, n_cols, n_features = feature_array.shape
    
    flat_features = feature_array.reshape(-1, n_features)
    valid_indices = np.flatnonzero(np.isfinite(flat_features).all(axis=1))
    flat_probabilities = np.full(flat_features.shape[0], np.nan, dtype='float32')

    for start in range(0, valid_indices.size, batch_size):
        batch_indices = valid_indices[start:start + batch_size]
        flat_probabilities[batch_indices] = estimator.predict_proba(flat_features[batch_indices])[:, 1]

    reference_grid = features.isel(band=0, drop=True)

    return (
        reference_grid.copy(data=flat_probabilities.reshape(n_rows, n_cols))
            .astype('float32').rename('mangrove_probability')
    )


def write_maps(probability_raster: xr.DataArray, threshold: float, output_path_stem: Path) -> None:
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


def write_maps_deprecated(probability_raster: xr.DataArray, threshold: float, output_path_stem: Path) -> None:
    """Write `<stem>_probability.tif` and the thresholded `<stem>_class.tif`."""

    probability_raster.rio.write_nodata(np.nan).rio.to_raster(
        f'{output_path_stem}_probability.tif',
        compress='deflate'
    )

    class_raster = (xr.where(probability_raster >= threshold, 1, 0)
                    .where(probability_raster.notnull()).astype('float32'))

    class_raster.rio.write_nodata(np.nan).rio.to_raster(
        f'{output_path_stem}_class.tif',
        compress='deflate'
    )