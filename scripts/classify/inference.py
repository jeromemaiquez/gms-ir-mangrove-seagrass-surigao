import numpy as np
import xarray as xr
import rioxarray as rxr

from pathlib import Path
import joblib

from model_train import aligned_probabilities
from auto_sample import mangrove_code_of
from data_prep import build_features, load_image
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
        probability_cube = probability_cube.rename({"class": "band"}).assign_coords(band=np.arange(1, n_classes + 1)) \
            .rio.write_nodata(np.nan)
        probability_cube.attrs.pop('long_name', None)
        # print(probability_cube.attrs)
        probability_cube.rio.to_raster(cube_path, compress="deflate", tiled=True)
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


def predict_new_aoi(
    image_path: Path,
    model_path: Path,
    output_path_stem: Path,
    chunk_size_pixels: int | None = 1_024,
    sr_scale_factor: float = 1e-4
) -> dict:
    """Map mangrove on a new image with a model exported by `fit_final_model`.
    
    Writes `<stem>_probability.tif` (mangrove probability) and `<stem>_class.tif` (class code,
    mangrove = the model's mangrove code); with more than two classes also 
    `<stem>`_class_probabilities.tif`. Returns the predicted mangrove area.
    `sr_scale_factor` must be the one used in training (it is not stored in the model file).
    """

    bundle = joblib.load(model_path)
    estimator, threshold, feature_cols = bundle['model'], bundle['threshold'], bundle['features']
    print(feature_cols)
    class_names = bundle.get('class_names', ['not_mangrove', 'mangrove'])   # older binary exports
    mangrove_code = bundle.get('mangrove_code', 1)

    # the features must be built exactly as in training: the export keeps the training config as text
    training_config = bundle['config']
    use_texture = training_config['use_texture'] == 'True'
    # print('use_texture: ', use_texture, 'type: ', type(use_texture))
    scene_standardize = training_config['scene_standardize'] == 'True'

    aoi = AOI(
        name=Path(image_path).stem,
        image_path=Path(image_path),
        sr_scale=sr_scale_factor
    )

    features = build_features(
        load_image(aoi, chunk_size_pixels), 
        # use_texture,
        # scene_standardize
    )

    # print(features.coords['band'])

    if 'n_jobs' in estimator.get_params():
        estimator.set_params(n_jobs=1)  # dask already runs blocks in parallel

    cube = predict_probability_cube(estimator, features, feature_cols, len(class_names))
    print(cube.rio.crs)
    write_maps(cube, threshold, output_path_stem,
               Config(class_scheme={name: () for name in class_names}))

    predicted = rxr.open_rasterio(f'{output_path_stem}_class.tif', masked=True,
                                  chunks=True).squeeze('band', drop=True)

    pixel_width, pixel_height = predicted.rio.resolution()
    n_mangrove, n_valid = int((predicted == mangrove_code).sum()), int(predicted.notnull().sum())

    return {
        'mangrove_area_km2': n_mangrove * abs(pixel_height * pixel_height) / 1e6,
        'mangrove_share_valid_pixels': n_mangrove / max(n_valid, 1),
        'threshold': threshold,
        'n_valid_pixels': n_valid
    }


def predict_new_aoi_binary_only(
    image_path: Path,
    model_path: Path,
    output_path_stem: Path,
    sr_scale_factor: float = 1e-4
) -> dict:
    """Binary-only version, for code that still has `predict_probability_raster` and the
    three-argument `write_maps`."""

    bundle = joblib.load(model_path)
    estimator, threshold, feature_cols = bundle['model'], bundle['threshold'], bundle['features']
    training_config = bundle['config']

    aoi = AOI(
        name=Path(image_path).stem, 
        image_path=Path(image_path),
        sr_scale=sr_scale_factor
    )

    features = build_features(
        load_image(aoi),
        training_config['use_texture'] == 'True',
        training_config['scene_standardize'] == 'True'
    )

    probability = predict_probability_raster(estimator, features, feature_cols)
    write_maps(probability, threshold, output_path_stem,
               config=Config(class_scheme={'mangrove': (), 'non_mangrove': ()}))

    pixel_width, pixel_height = probability.rio.resolution()
    valid = probability.notnull()
    n_mangrove, n_valid = int(((probability >= threshold) & valid).sum()), int(valid.sum())

    return {
        'mangrove_area_km2': n_mangrove * abs(pixel_width * pixel_height) / 1e6,
        'mangrove_share_valid_pixels': n_mangrove / max(n_valid, 1),
        'threshold': threshold,
        'n_valid_pixels': n_valid
    }

