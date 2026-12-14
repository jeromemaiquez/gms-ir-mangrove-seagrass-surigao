import numpy as np
import pandas as pd
import geopandas as gpd
from rasterio.enums import Resampling
from rasterio.features import shapes
from shapely.geometry import box, shape
import xarray as xr
import rioxarray as rxr
from scipy import ndimage
from scipy.spatial import KDTree
from rioxarray.exceptions import NoDataInBounds
from geocube.api.core import make_geocube

from pathlib import Path
import logging

logger = logging.getLogger("spatial_validation")

from ml_config import AOI, Config


def validate_label_generation_config(config: Config) -> None:
    if config.land_cover_path is None or config.mangrove_raster_path is None:
        raise ValueError('auto_generate_labels needs land_cover_path and mangrove_raster_path')
    if not config.land_cover_mangrove_values or not config.land_cover_negative_values:
        raise ValueError('auto_generate_labels needs land_cover_mangrove_values and '
                         'land_cover_negative_values (the negative class must be explicit)')
    if config.point_density_per_sqkm <= 0 or config.min_point_distance_m <= 0:
        raise ValueError('point density and minimum point distance must be positive')


def align_to_reference_grid(raster: xr.DataArray, reference_grid: xr.DataArray) -> xr.DataArray:
    """Guard against float-coordinate jitter between a rasterized layer and the image grid."""

    if raster.shape == reference_grid.shape:
        return raster.assign_coords(x=reference_grid.x, y=reference_grid.y)
    return raster.interp_like(reference_grid, method='nearest')


def land_cover_class_mask(config: Config, class_values: tuple, reference_grid: xr.DataArray) -> np.ndarray:
    """Boolean (y, x) array: True where the land cover polygons of 'class_values' cover a pixel.
    Each class group is rasterized on its own, so string or integer class codes both work."""

    template = reference_grid.rio.reproject(config.land_cover_crs)
 
    footprint = gpd.GeoSeries(
        [box(*template.rio.bounds())], 
        crs=template.rio.crs
    )
    valid_mask = template.notnull().values

    if (template.rio.nodata is not None) and (not np.isnan(template.rio.nodata)):
        valid_mask &= template.values != template.rio.nodata

    # valid_geoms = [shape(geom) for geom, val in shapes(
    #     valid_mask.astype(np.uint8), mask=valid_mask, transform=reference_grid.rio.transform()
    # )]

    # bbox is reprojected to the file's crs by the pyogrio engine (default in geopandas >= 1.0)
    land_cover = gpd.read_file(config.land_cover_path, bbox=footprint)
    land_cover = land_cover.to_crs(reference_grid.rio.crs)
    # land_cover = land_cover.clip(gpd.GeoDataFrame(geometry=valid_geoms, crs=reference_grid.rio.crs))

    subset = land_cover[land_cover[config.land_cover_class_col].isin(class_values)]
    if subset.empty:
        return np.zeros(reference_grid.shape, dtype=bool)
    subset = subset.assign(flag=1.0)[['flag', 'geometry']]
    
    rasterized = make_geocube(vector_data=subset, measurements=['flag'], like=reference_grid, fill=0.0)
    rasterized = rasterized.where(reference_grid.notnull())
    return (align_to_reference_grid(rasterized['flag'], reference_grid) > 0).values


def mangrove_raster_mask(config: Config, reference_grid: xr.DataArray) -> np.ndarray:
    """Boolean (y, x) array: True where the mangrove raster holds a mangrove value."""
    
    raster = rxr.open_rasterio(config.mangrove_raster_path, masked=True).squeeze("band", drop=True)
    
    try:    # clip before reprojecting such that a large (e.g., global) raster is never fully read
        raster = raster.rio.clip_box(*reference_grid.rio.transform_bounds(raster.rio.crs))
    except NoDataInBounds:
        logger.warning("Mangrove raster does not overlap this AOI; treating it as empty.")
        return np.zeros(reference_grid.shape, dtype=bool)

    matched = raster.rio.reproject_match(reference_grid, resampling=Resampling.nearest)
    matched = matched.where(reference_grid.notnull())
    return matched.isin(list(config.mangrove_raster_mangrove_values)).values


def erode_mask(mask: np.ndarray, n_pixels: int) -> np.ndarray:
    """Shrink a boolean mask by `n_pixels` to drop boundary (mixed or misaligned) pixels."""

    return ndimage.binary_erosion(mask, iterations=n_pixels) if n_pixels > 0 else mask


def build_label_raster_from_datasets(aoi: AOI, template_image: xr.DataArray, config: Config) -> xr.DataArray:
    """
    (y, x) label raster {1 = mangrove, 0 = negative, NaN = unlabelled} on the image grid.
        mangrove = land cover mangrove classes UNION mangrove raster
        negative = land cover negative classes AND NOT mangrove (union wins on disagreement)
    """

    reference_grid = template_image.isel(band=0, drop=True)
    land_cover_mangrove = land_cover_class_mask(config, config.land_cover_mangrove_values, reference_grid)
    land_cover_negative = land_cover_class_mask(config, config.land_cover_negative_values, reference_grid)
    
    raster_mangrove = mangrove_raster_mask(config, reference_grid)

    mangrove = land_cover_mangrove | raster_mangrove
    negative = land_cover_negative & ~mangrove

    pixel_width, pixel_height = reference_grid.rio.resolution()
    sqkm_per_pixel = abs(pixel_width * pixel_height) / 1e6
    
    logger.info(
        " %s: mangrove %.2f km2, negative %.2f km2, land-cover-negative but "
        "raster-mangrove (relabelled mangrove) %.2f km2",
        aoi.name,
        mangrove.sum() * sqkm_per_pixel,
        negative.sum() * sqkm_per_pixel,
        (land_cover_negative & raster_mangrove).sum() * sqkm_per_pixel
    )

    mangrove = erode_mask(mangrove, config.n_edge_erosion_pixels),
    negative = erode_mask(negative, config.n_edge_erosion_pixels)

    label_array = np.full(reference_grid.shape, np.nan, dtype='float32')
    label_array[negative] = 0.0
    label_array[mangrove] = 1.0

    return reference_grid.copy(data=label_array).astype('float32')


def thin_by_minimum_distance(coordinates: np.ndarray, min_dist_meters: float, random_generator: np.random.Generator) -> np.ndarray:
    """Greedy random thinning: returns indices of points no two of which are within minimum distance."""

    order = random_generator.permutation(len(coordinates))
    neighbors = KDTree(coordinates).query_ball_point(coordinates, r=min_dist_meters)
    keep = np.ones(len(coordinates), dtype=bool)

    for index in order:
        if not keep[index]:
            continue
        for neighbor in neighbors[index]:
            if neighbor != index:
                keep[neighbor] = False

    return np.flatnonzero(keep)


def generate_points(label_raster: xr.DataArray, config: Config, random_generator: np.random.Generator) -> pd.DataFrame:
    """Randm labelled points (pixel centres) at the requested density, separated by at least
    the minimum distance. One density over ALL labelled area, so the class mix stays natural."""

    pixel_width, pixel_height = label_raster.rio.resolution()
    label_values = label_raster.values
    
    row_indices, col_indices = np.nonzero(np.isfinite(label_values))
    labelled_area_sqkm = (row_indices.size * abs(pixel_width * pixel_height)) / 1e6
    n_target_points = int(round(config.point_density_per_sqkm * labelled_area_sqkm))

    packing_limit = 1.1547e6 / config.min_point_distance_m ** 2 # hexagonal packing
    if config.point_density_per_sqkm > packing_limit:
        logger.warning(
            'Requested density %.0f /km2 exceeds the packing limit %.0f /km2 for a %.0f m minimum distance.',
            config.point_density_per_sqkm,
            packing_limit,
            config.min_point_distance_m
        )

    n_candidates = min(row_indices.size, int(np.ceil(n_target_points * config.candidate_oversampling_factor)))
    chosen = random_generator.choice(row_indices.size, size=n_candidates, replace=False)
    rows, cols = row_indices[chosen], col_indices[chosen]
    
    x_values = label_raster['x'].values[cols]
    y_values = label_raster['y'].values[rows]

    kept = thin_by_minimum_distance(np.column_stack([x_values, y_values]),
                                    config.min_point_distance_m, random_generator)

    if kept.size > n_target_points:
        kept = random_generator.choice(kept, size=n_target_points, replace=False)
    elif kept.size < n_target_points:
        logger.warning(
            'Only %d of %d target points survived distance thinning; '
            'raise candidate_oversampling_factor or lower the density / minimum distance.',
            kept.size, n_target_points
        )

    return pd.DataFrame({
        'x': x_values[kept], 
        'y': y_values[kept],
        'label': label_values[rows[kept], cols[kept]].astype(int)
    })


def save_points_for_inspection(points: pd.DataFrame, crs, path: Path) -> None:
    """Write generated points to a GeoPackage so they can be checked in QGIS."""

    gpd.GeoDataFrame(
        points, 
        geometry=gpd.points_from_xy(points['x'], points['y']),
        crs=crs
    ).to_file(path, driver='GPKG')


def sample_aoi_from_points(aoi: AOI, features: xr.DataArray, points: pd.DataFrame, config: Config, random_generator: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Same output contract as `sample_aoi`: (balanced_samples, natural_samples), built from
    generated points instead of from a hand-labelled raster."""

    point_features = features.sel(
        x=xr.DataArray(points['x'].to_numpy(), dims='point'),
        y=xr.DataArray(points['y'].to_numpy(), dims='point'),
        method='nearest'
    )

    df = pd.DataFrame(point_features.transpose('point', 'band').values,
                      columns=[str(name) for name in point_features['band'].values])

    df.insert(0, 'label', points['label'].to_numpy())
    df.insert(0, 'y', points['y'].to_numpy())
    df.insert(0, 'x', points['x'].to_numpy())
    df.insert(0, 'aoi', aoi.name)
    df = df.dropna().reset_index(drop=True)

    labels = df['label'].to_numpy()

    natural_indices = random_generator.choice(
        len(df), size=min(config.n_test_max, len(df)), replace=False
    )

    balanced_indices = np.concatenate([
        random_generator.choice(
            np.flatnonzero(labels == class_label),
            size=min(config.n_per_class_train, int((labels ==  class_label).sum())),
            replace=False
        )
        for class_label in (0, 1) if (labels == class_label).any()
    ])

    return (df.iloc[balanced_indices].reset_index(drop=True),
            df.iloc[natural_indices].reset_index(drop=True))