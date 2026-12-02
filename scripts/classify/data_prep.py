import numpy as np
import pandas as pd
import geopandas as gpd

import xarray as xr
import rioxarray as rxr

from geocube.api.core import make_geocube

from ml_config import AOI

BAND_NAMES = ['coastal_blue', 'blue', 'green', 'green_ii', 'yellow', 'red', 'red_edge', 'nir']


def load_image(aoi: AOI) -> xr.DataArray:
    """Open a multi-band raster lazily-ish as (band, y, x) float32 reflectance with NaN nodata."""
    
    da = rxr.open_rasterio(aoi.image_path, masked=True, chunks=True).astype('float32') * aoi.scale
    
    if da.sizes['band'] != len(BAND_NAMES):
        raise ValueError(f"{aoi.name}: expected {len(BAND_NAMES)} bands, got {da.sizes['band']}")

    if not da.rio.crs.is_projected:
        raise ValueError(f"{aoi.name}: reproject to a metric CRS (e.g., UTM) first; "
                         "blocks and buffers are defined in meters.")

    return da.assign_coords(band=BAND_NAMES)


def rasterize_labels(aoi: AOI, template: xr.DataArray) -> xr.DataArray:
    """Burn labelled points/polygons onto the image grid -> (y, x) array of {1, 0, NaN}."""

    gdf = gpd.read_file(aoi.labels_path).to_crs(template.rio.crs)
    ref = template.isel(band=0, drop=True)

    # Use geocube package to rasterize points onto an image
    cube = make_geocube(
        vector_data=gdf,
        measurements=[aoi.label_col],
        like=ref,
        fill=np.nan
    )

    lab = cube[aoi.label_col].astype("float32")

    # Guard against float-coordinate jitter between geocube output and the image grid
    return lab.assign_coords(x=ref.x, y=ref.y) if lab.shape == ref.shape else lab.interp_like(ref)


def _nd(a: xr.DataArray, b: xr.DataArray) -> xr.DataArray:
    return (a - b) / (a + b)


def build_features(
    img: xr.DataArray,
    mangrove_indices: bool = True,
    use_texture: bool = True,
    scene_standardize: bool = False
) -> xr.DataArray:
    """Return (band, y, x) stack of raw bands + indices (+ simple texture)."""

    c, b, g, g2, y, r, re, n = (img.sel(band=k, drop=True) for k in BAND_NAMES)
    raw_bands = [c, b, g, g2, y, r, re, n]

    # First set of features: spectral bands
    feats = {band_name: band_da for band_name, band_da in zip(BAND_NAMES, raw_bands)}

    # Additional set of features: spectral indices
    feats |= {
        'ndvi': _nd(n, r),
        'gndvi': _nd(n, g),
        'ndwi': _nd(g, n),
        'ndre': _nd(n, re),
        'evi2': 2.5 * (n - r) / (n + 2.4 * r + 1.0),
        'vari': (g - r) / (g + r - b),
        'brightness': xr.concat(raw_bands, dim='_stack').sum(dim='_stack'),
    }

    # Additional set of features: mangrove-specific indices from literature
    if mangrove_indices:
        feats |= {
            'cmri': feats['ndvi'] - feats['ndwi'],
            'mmri': _nd(
                np.abs(feats['ndwi']), 
                np.abs(feats['ndvi'])
            ),
            'mvdi': (
                ((re - r) * (n + r))
                / ((n - re) * (n - r))
            )
        }

    if use_texture: # local std in a 5x5 window: cheap proxy for canopy roughness
        for k in ('nir', 'ndvi'):
            feats[f'{k}_std5'] = feats[k].rolling(x=5, y=5, center=True, min_periods=13).std()

    stack = xr.concat(list(feats.values()), dim=pd.Index(list(feats), name='band'))
    stack = stack.where(np.isfinite(stack)) # inf from zero-division -> NaN
    
    if scene_standardize:   # label-free, so can be applied identically to unseen scenes
        stack = (stack - stack.mean(('x', 'y'))) / stack.std(('x', 'y'))

    return stack.rio.write_crs(img.rio.crs)