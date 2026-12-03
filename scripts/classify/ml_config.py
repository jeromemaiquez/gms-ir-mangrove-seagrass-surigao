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
    labels_path: Path
    label_col: str = "label"
    sr_scale: float = 1e-4     # PlanetScope SR integers -> reflectance (set 1.0 if already scaled)


@dataclass
class Config:
    """
    Configuration settings for model training and testing.
    """
    out_dir: Path = Path("output/cv_results")
    seed: int = 42
    n_per_class_train: int = 500        # px per AOI, balanced sample used for training/tuning
    n_test_max: int = 5_000             # px per AOI, natural-prevalence sample used for testing
    block_size_m: float = 500.0         # >= autocorrelation range of features/labels
    buffer_m: float = 200.0             # dead zone around validation folds ("block" scheme only)
    inner_scheme: str = "aoi"           # "aoi" or "block"
    n_inner_splits: int = 5             # only used for "block"
    model_name: str = "rf"              # "rf" or "hgb"
    n_search_iterations: int = 20
    n_rf_trees: int = 300
    scoring: str = "average_precision"
    mangrove_indices: bool = True
    use_texture: bool = True
    scene_standardize: bool = False     # per-scene z-score (label-free, usable at deployment)
    n_bootstrap_reps: int = 300         # block-bootstrap replicates for test-metric CIs
    write_test_maps: bool = True        
    feature_cols: list[str] = field(default_factory=list)   # filled after building
