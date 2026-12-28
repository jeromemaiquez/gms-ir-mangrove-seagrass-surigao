import numpy as np
import pandas as pd
import geopandas as gpd

import xarray as xr
import rioxarray as rxr

from geocube.api.core import make_geocube

from ml_config import AOI

BAND_NAMES = ['coastal_blue', 'blue', 'green', 'green_ii', 'yellow', 'red', 'red_edge', 'nir']
POSITIVE_CLASS_LABEL = 1  # mangrove; 0 = terrestrial / other dense forest
TEXTURE_WINDOW_SIZE = 5  # pixels per side of the moving window used for local texture
TEXTURE_MINIMUM_VALID_PIXELS = int(TEXTURE_WINDOW_SIZE**2 / 2) + 1  # more than half of the 5 x 5 window must be valid
AOI_COORDINATE_OFFSET_METERS = 1e9  # keeps AOIs far apart so neighbour searches never cross AOIs
NON_FEATURE_COLS = {"aoi", "x", "y", "label", "block", "aoi_separated_x", "aoi_separated_y"}
PIXEL_CLASS_CODES = {'mangrove': 1, 'non_mangrove_vegetation': 2, 'water': 3, 'other': 4}


def load_image(aoi: AOI, chunk_size_pixels: int | None = None) -> xr.DataArray:
    """Open a multi-band raster lazily-ish as (band, y, x) float32 reflectance with NaN nodata."""
    
    chunks = (None if chunk_size_pixels is None
              else {"band": -1, "y": chunk_size_pixels, "x": chunk_size_pixels})
    
    image = rxr.open_rasterio(aoi.image_path, masked=True, chunks=chunks).astype('float32') * aoi.sr_scale
    
    if image.sizes['band'] != len(BAND_NAMES):
        raise ValueError(f"{aoi.name}: expected {len(BAND_NAMES)} bands, got {image.sizes['band']}")

    if not image.rio.crs.is_projected:
        raise ValueError(f"{aoi.name}: reproject to a metric CRS (e.g., UTM) first; "
                         "blocks and buffers are defined in meters.")

    return image.assign_coords(band=BAND_NAMES)


def rasterize_labels(aoi: AOI, template_image: xr.DataArray) -> xr.DataArray:
    """Burn labelled points/polygons onto the image grid -> (y, x) array of {1, 0, NaN}."""

    if aoi.labels_path is None:
        raise ValueError(f'{aoi.name}: labels_path is required unless '
                         'config.auto_generate_labels is True')
    label_samples = gpd.read_file(aoi.labels_path).to_crs(template_image.rio.crs)
    reference_grid = template_image.isel(band=0, drop=True)

    # Use geocube package to rasterize points onto an image
    rasterized = make_geocube(
        vector_data=label_samples,
        measurements=[aoi.label_col],
        like=reference_grid,
        fill=np.nan
    )

    label_raster = rasterized[aoi.label_col].astype("float32")

    # Guard against float-coordinate jitter between geocube output and the image grid
    if label_raster.shape == reference_grid.shape:
        return label_raster.assign_coords(x=reference_grid.x, y=reference_grid.y)
    return label_raster.interp_like(reference_grid, method="nearest")


def safe_divide(numerator: xr.DataArray, denominator: xr.DataArray) -> xr.DataArray:
    """Division that gives NaN, without any warning, wherever the denominator is zero.
    
    Why not use xarray? xarray silences divide-by-zero warnings only for in-memory arrays.
    With dask-backed (chunked) arrays the division runs later, inside dask worker threads, where
    that protection no longer applies, so every chunk containing a zero would warn."""

    # return numerator / denominator.where(denominator != 0)
    with np.errstate(divide='ignore', invalid='ignore'):
        return numerator / denominator


def normalized_difference(first_band: xr.DataArray, second_band: xr.DataArray) -> xr.DataArray:
    # return (first_band - second_band) / (first_band + second_band)
    return safe_divide(first_band - second_band, first_band + second_band)


def build_features(
    image: xr.DataArray,
    mangrove_indices: bool = True,
    use_texture: bool = True,
    scene_standardize: bool = False,
    only_invariant: bool = False
) -> xr.DataArray:
    """Return (band, y, x) stack of raw bands + indices (+ simple texture)."""

    raw_bands = (image.sel(band=k, drop=True) for k in BAND_NAMES)
    # print(list(raw_bands))

    # First set of features: spectral bands
    features = {band_name: band_da for band_name, band_da in zip(BAND_NAMES, raw_bands)}
    # print(features)

    # Additional set of features: spectral indices
    features |= {
        'ndvi': normalized_difference(features['nir'], features['red']),
        'gndvi': normalized_difference(features['nir'], features['green']),
        'ndwi': normalized_difference(features['green'], features['nir']),
        # 'evi2': 2.5 * (features['nir'] - features['red']) / (features['nir'] + 2.4 * features['red'] + 1.0),
        'evi2': safe_divide(2.5 * (features['nir'] - features['red']), features['nir'] + 2.4 * features['red'] + 1.0),
        # 'vari': (features['green'] - features['red']) / (features['green'] + features['red'] - features['blue']),
        'vari': safe_divide(features['green'] - features['red'], features['green'] + features['red'] - features['blue']),
        # 'brightness': xr.concat(list(features.values()), dim='_stack').sum(dim='_stack'),
    }

    # Additional set of features: mangrove-specific indices from literature
    if mangrove_indices:
        features |= {
            'cmri': features['ndvi'] - features['ndwi'],
            'mmri': normalized_difference(
                np.abs(features['ndwi']), 
                np.abs(features['ndvi'])
            ),
            'mvdi': safe_divide(
                ((features['red_edge'] - features['red']) * (features['nir'] + features['red'])),
                ((features['nir'] - features['red_edge']) * (features['nir'] - features['red']))
            )
        }
        
    if use_texture: # local std in a 5x5 window: cheap proxy for canopy roughness
        # print('adding texture to features')
        for nd in ('nir', 'ndvi'):
            if nd not in features:
                continue
            features[f'{nd}_std{TEXTURE_WINDOW_SIZE}'] = features[nd].rolling(
                x=TEXTURE_WINDOW_SIZE, 
                y=TEXTURE_WINDOW_SIZE, 
                center=True, 
                min_periods=TEXTURE_MINIMUM_VALID_PIXELS
            ).std()

    if only_invariant:
        for band in BAND_NAMES:
            features.pop(band, None)

    # print('features: ', list(features.keys()))

    feature_stack = xr.concat(list(features.values()), dim=pd.Index(list(features), name='band'))
    feature_stack = feature_stack.where(np.isfinite(feature_stack)) # inf from zero-division -> NaN
    
    if scene_standardize:   # label-free, so can be applied identically to unseen scenes
        band_mean = feature_stack.mean(('x', 'y')).compute()
        band_std = feature_stack.std(('x', 'y')).compute()
        feature_stack = safe_divide(feature_stack - band_mean, band_std)

    if feature_stack.chunks is not None:
        feature_stack = feature_stack.chunk({'band': -1})

    return feature_stack.rio.write_crs(image.rio.crs)