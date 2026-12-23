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

from .ml_config import AOI, Config
from .data_prep import normalized_difference

MANGROVE_CLASS_NAME = 'mangrove'
PIXEL_CLASS_CODES = {'mangrove': 1, 'non_mangrove_vegetation': 2, 'water': 3, 'other': 4}


def class_names_of(config: Config) -> list[str]:
    """Training class names in label-code order (binary default: not_mangrove = 0, mangrove = 1)."""
    return ['not_mangove', MANGROVE_CLASS_NAME] if config.class_scheme is None \
        else list(config.class_scheme)


def mangrove_code_of(config: Config) -> int:
    return class_names_of(config).index(MANGROVE_CLASS_NAME)


def available_source_class_names(config: Config) -> tuple:
    """Source classes the active labelling route can produce."""
    if config.labeling_method == 'spectral_indices':
        return tuple(PIXEL_CLASS_CODES)
    return (MANGROVE_CLASS_NAME,) + (tuple(config.land_cover_source_classes) or ('non_mangrove',))


def resolve_class_scheme(config: Config, available_names) -> dict:
    """The scheme to train with, checked against the source classes that exist."""

    available_names = tuple(available_names)

    if config.class_scheme is None:     # binary: mangrove vs. every other source class
        others = tuple(name for name in available_names if name != MANGROVE_CLASS_NAME)
        return {'not_mangrove': others, MANGROVE_CLASS_NAME: (MANGROVE_CLASS_NAME,)}

    if MANGROVE_CLASS_NAME not in config.class_scheme:
        raise ValueError(f'class_scheme needs a "{MANGROVE_CLASS_NAME}" key')

    used = [name for group in config.class_scheme.values() for name in group]
    unknown = sorted(set(used) - set(available_names))

    if unknown:
        raise ValueError(f'class scheme uses unknown source classes {unknown}; '
                         f'available: {sorted(available_names)}')

    if len(used) != len(set(used)) or any(len(group) == 0 for group in config.class_scheme.values()):
        raise ValueError('class_scheme groups must be non-empty and must not share source classes')
    
    return dict(config.class_scheme)


def collapse_source_classes(source_masks: dict, config: Config) -> np.ndarray:
    """(y, x) float32 label array: the index of each pixel's training class in the scheme
    (binary default: 0 / 1), NaN where no source class of the scheme applies.""" 

    scheme = resolve_class_scheme(config, source_masks)
    shape = next(iter(source_masks.values())).shape
    label_array = np.full(shape, np.nan, dtype='float32')

    for training_code, source_names in enumerate(scheme.values()):
        for name in source_names:
            label_array[source_masks[name]] = training_code

    return label_array


def validate_label_generation_config(config: Config) -> None:
    if config.mangrove_raster_path is None:
        raise ValueError('auto_generate_labels needs mangrove_raster_path')
    if config.labeling_method == 'land_cover':
        if config.land_cover_path is None or not config.land_cover_mangrove_values:
            raise ValueError('labeling_method "land_cover" needs land_cover_path and '
                             'land_cover_mangrove_values')
        if not config.land_cover_source_classes and not config.land_cover_negative_values:
            raise ValueError('labeling_method "land_cover" needs land_cover_source_classes or '
                             'land_cover_negative_values (the non-mangrove classes must be explicit)')
    elif config.labeling_method != 'spectral_indices':
        raise ValueError(f'unknown labeling_method "{config.labeling_method}"')

    resolve_class_scheme(config, available_source_class_names(config))
    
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

    # bbox is reprojected to the file's crs by the pyogrio engine (default in geopandas >= 1.0)
    land_cover = gpd.read_file(config.land_cover_path, bbox=footprint)
    land_cover = land_cover.to_crs(reference_grid.rio.crs)
    # land_cover = land_cover.clip(gpd.GeoDataFrame(geometry=valid_geoms, crs=reference_grid.rio.crs))

    subset = land_cover[land_cover[config.land_cover_class_col].isin(class_values)]
    if subset.empty:
        return np.zeros(reference_grid.shape, dtype=bool)
    subset = subset.assign(flag=1.0)[['flag', 'geometry']]
    
    rasterized = make_geocube(vector_data=subset, measurements=['flag'], like=reference_grid, fill=0.0)
    flag = align_to_reference_grid(rasterized['flag'], reference_grid)
    return ((flag > 0) & reference_grid.notnull()).values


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
    """Shrink a boolean mask by `n_pixels` to drop boundary (mixed or misaligned) pixels.
    The image border is not a class boundary, so it must not erode the mask (border_values=1)."""

    return ndimage.binary_erosion(mask, iterations=n_pixels, border_value=1) if n_pixels > 0 else mask


def build_label_raster_from_datasets(aoi: AOI, template_image: xr.DataArray, config: Config) -> xr.DataArray:
    """
    (y, x) label raster on the image grid: the training-class code (index in the class scheme),
    NaN unlabelled.
        mangrove        = land cover mangrove classes UNION mangrove raster
        other sources   = each land cover source class AND NOT mangrove (union wins on disagreement)
    Source classes are grouped into training classes by `config.class_scheme`.
    """

    reference_grid = template_image.isel(band=0, drop=True)
    mangrove = (land_cover_class_mask(config, config.land_cover_mangrove_values, reference_grid)
                | mangrove_raster_mask(config, reference_grid))
    source_class_values = (config.land_cover_source_classes
                           or {'non_mangrove': config.land_cover_negative_values})

    pixel_width, pixel_height = reference_grid.rio.resolution()
    sqkm_per_pixel = abs(pixel_width * pixel_height) / 1e6

    source_masks = {MANGROVE_CLASS_NAME: erode_mask(mangrove, config.n_edge_erosion_pixels)}
    areas = {MANGROVE_CLASS_NAME: mangrove.sum() * sqkm_per_pixel}

    for name, values in source_class_values.items():
        class_mask = land_cover_class_mask(config, values, reference_grid) & ~mangrove
        source_masks[name] = erode_mask(class_mask, config.n_edge_erosion_pixels)
        areas[name] = class_mask.sum() * sqkm_per_pixel
    
    logger.info("  %s: %s", aoi.name, ", ".join(f"{name} {area:.2f} km2" for name, area in areas.items()))

    label_array = collapse_source_classes(source_masks, config)

    return reference_grid.copy(data=label_array).astype('float32')


def build_label_raster_from_spectral_indices(aoi: AOI, template_image: xr.DataArray, config: Config) -> xr.DataArray:
    """
    (y, x) label raster {1 = mangrove, 0 = not mangrove, NaN = unlabelled} on the image grid.

    Each valid pixel gets one class, from its raw ndvi / ndwi and the mangrove raster:
        mangrove                ndvi > vegetation threshold, inside the mangrove raster shrunk by the buffer
        non_mangrove_vegatation ndvi > vegetation threshold, outside the mangrove raster grown by the buffer
        water                   ndwi > water ndwi threshold and ndvi < water ndvi threshold
        other                   every remaining valid pixel
    Vegetation pixels within the buffer of the raster edge are left unlabelled (mixed pixels)
    The label raster holds training-class codes, and `config.class_scheme` groups the source classes.
    """
    reference_grid = template_image.isel(band=0, drop=True)
    red, green, nir = (template_image.sel(band=name, drop=True) for name in ('red', 'green', 'nir'))

    # indices come from the reflectance bands, never from `features`: with scene_standardize=True
    # the feature indices are z-scores and the threshold below would be meaningless
    ndvi = normalized_difference(nir, red).compute().values
    ndwi = normalized_difference(green, nir).compute().values
    is_valid = np.isfinite(ndvi) & np.isfinite(ndwi)    # nodata must never become a negative

    buffer_pixels = int(round(config.exclusion_buffer_meters / abs(reference_grid.rio.resolution()[0])))
    inside_raster = mangrove_raster_mask(config, reference_grid)
    shrunk_raster = erode_mask(inside_raster, buffer_pixels)
    grown_raster = (ndimage.binary_dilation(inside_raster, iterations=buffer_pixels)
                    if buffer_pixels > 0 else inside_raster)

    is_vegetation = is_valid & (ndvi > config.vegetation_ndvi_threshold)
    is_water = (is_valid & (ndwi > config.water_ndwi_threshold)
                & (ndvi < config.water_ndvi_threshold))

    pixel_class = np.zeros(ndvi.shape, dtype='uint8')   # 0 = unlabelled
    pixel_class[is_valid] = PIXEL_CLASS_CODES['other']
    pixel_class[is_water] = PIXEL_CLASS_CODES['water']
    pixel_class[is_vegetation & ~grown_raster] = PIXEL_CLASS_CODES['non_mangrove_vegetation']
    pixel_class[is_vegetation & grown_raster & ~shrunk_raster] = 0  # mixed pixels at the raster edge
    pixel_class[is_vegetation & shrunk_raster] = PIXEL_CLASS_CODES['mangrove']

    pixel_width, pixel_height = reference_grid.rio.resolution()
    sqkm_per_pixel = abs(pixel_width * pixel_height) / 1e6
    class_pixel_counts = np.bincount(pixel_class.ravel(), minlength=len(PIXEL_CLASS_CODES) + 1)
    logger.info(' %s: %s, unlabelled mixed-edge %.2f km2', aoi.name, ', '.join(
        f'{name} {class_pixel_counts[code] * sqkm_per_pixel:.2f} km2'
        for name, code in PIXEL_CLASS_CODES.items()),
        (is_vegetation & grown_raster & ~shrunk_raster).sum() * sqkm_per_pixel
    )

    source_masks = {name: pixel_class == code for name, code in PIXEL_CLASS_CODES.items()}
    label_array = collapse_source_classes(source_masks, config)
    return reference_grid.copy(data=label_array).astype('float32')


LABEL_RASTER_BUILDERS = {
    'land_cover': build_label_raster_from_datasets,
    'spectral_indices': build_label_raster_from_spectral_indices
}


def build_label_raster(aoi: AOI, template_image: xr.DataArray, config: Config) -> xr.DataArray:
    """Choose the labelling route with `config.labeling_method`."""
    return LABEL_RASTER_BUILDERS[config.labeling_method](aoi, template_image, config)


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
        for class_label in np.unique(labels)
    ])

    return (df.iloc[balanced_indices].reset_index(drop=True),
            df.iloc[natural_indices].reset_index(drop=True))