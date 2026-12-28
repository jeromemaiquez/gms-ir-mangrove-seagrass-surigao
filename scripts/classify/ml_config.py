"""
Declaration of AI usage: script was written with LLM assistance (Claude).
"""

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class AOI:
    """
    One area of interest = one image + labelled polygons (column `label_col`: 1 or 0).
    """
    name: str
    image_path: Path
    labels_path: Path | None = None
    label_col: str = "label"
    sr_scale: float = 1e-4     # PlanetScope SR integers -> reflectance (set 1.0 if already scaled)


@dataclass
class Config:
    """
    Configuration settings for model training and testing.
    """
    out_dir: Path = Path("output/model_outputs")
    interim_dir: Path = Path("interim")
    seed: int = 42
    n_per_class_train: int = 500                # px per AOI, balanced sample used for training/tuning
    n_test_max: int = 5_000                     # px per AOI, natural-prevalence sample used for testing
    block_size_m: float = 500.0                 # >= autocorrelation range of features/labels
    buffer_m: float = 200.0                     # dead zone around validation folds ("block" scheme only)
    inner_scheme: str = "aoi"                   # "aoi" or "block"
    n_inner_splits: int = 5                     # only used for "block"
    model_name: str = "random_forest"           # "rf" or "hgb"
    n_search_iterations: int = 20
    n_rf_trees: int = 300
    scoring: str = "mangrove_average_precision"
    mangrove_indices: bool = True
    use_texture: bool = True
    scene_standardize: bool = False             # per-scene z-score (label-free, usable at deployment)
    only_invariant_features: bool = False       # if True, excludes scene-variant features such as per-band SR (for debugging)
    n_bootstrap_reps: int = 300                 # block-bootstrap replicates for test-metric CIs
    write_test_maps: bool = True        
    chunk_size_pixels: int | None = None        # None: read whole image; e.g. 1024 = lazy dask chunks
    feature_cols: list[str] = field(default_factory=list)   # filled after building
    # --- automatic label generation parameters
    auto_generate_labels: bool = False
    point_density_per_sqkm: int = 150           # auto-generated label samples per square km
    min_point_distance_m: int = 30              # minimum distance between auto-generated points
    candidate_oversampling_factor: float = 4.0  # candidates drawn before distance thinning
    land_cover_source_classes: dict = field(default_factory=dict)   # assigns names to groups of LULC classes in reference dataset
    class_scheme: dict | None = None            # input classes for training of the model
    # --- automatic label generation from spectral indices
    labeling_method: str = 'spectral_indices'
    vegetation_ndvi_threshold: float = 0.6
    water_ndwi_threshold: float = 0.0
    water_ndvi_threshold: float = 0.0
    exclusion_buffer_meters: float = 30.0
    # negative_classes: tuple = ('non_mangrove_vegetation', 'water', 'other')     # classes labeled 0
    # --- automatic label generation from land cover dataset
    n_edge_erosion_pixels: int = 3              # shrink class masks to avoid mixed pixels
    land_cover_path: Path | None = None
    land_cover_crs: str = 'ESRI:102457'
    land_cover_class_col: str = 'ENR_CLCODE' 
    land_cover_mangrove_values: tuple = ('01007',)
    land_cover_negative_values: tuple = ('01001', '01004', '01010', '01013', '01014', '01015', '01016', '01017', '01019', '01020')
    mangrove_raster_path: Path | None = None
    mangrove_raster_mangrove_values: tuple = (1,)   # raster values counted as mangrove
    
    
