import numpy as np
import xarray as xr

from pathlib import Path

def predict_probability_raster(estimator, features: xr.DataArray, feature_cols: list[str], batch_size: int = 100_000) -> xr.DataArray:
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