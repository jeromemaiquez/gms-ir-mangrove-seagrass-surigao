import argparse
from pathlib import Path
import json
import logging

from ml_config import AOI, Config
import orchestration


def parse_args():
    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument('--aoi-json', type=Path, required=True, 
        help='JSON list: [{"name":...,"image_path":...,"labels_path":...,"label_col":"label", ...}]')
    argument_parser.add_argument('--out-dir', type=Path, default=Path('output/model_outputs'))
    argument_parser.add_argument('--model', default='random_forest',
        choices=['random_forest', 'hist_gradient_boosting'])
    argument_parser.add_argument('--inner', default='aoi', choices=['aoi', 'block'])
    argument_parser.add_argument('--auto-generate-labels', type=bool, default=False, 
        help='If True, automatically generates labeled samples from specified datasets for land & mangrove cover.')
    argument_parser.add_argument('--land-cover-path', type=Path, default=None,
        help='Path to land cover for label generation.')
    argument_parser.add_argument('--mangrove-raster-path', type=Path, default=None,
        help='Path to mangrove cover for label generation.')
    argument_parser.add_argument('--chunk-size-pixels', type=int, default=None,
        help='None: read whole image; e.g. 1024 = lazy dask chunks')

    arguments = argument_parser.parse_args()
    return arguments


def main(aois: list[AOI], config: Config) -> None:
    config.out_dir.mkdir(parents=True, exist_ok=True)
    features_by_aoi, balanced_samples, natural_samples = orchestration.prepare_data(aois, config)
    fold_results = orchestration.run_leave_one_aoi_out(features_by_aoi, balanced_samples, natural_samples, config)
    fold_results.to_csv(config.out_dir / 'outer_fold_results.csv', index=False)

    summary = orchestration.summarize_results(fold_results)
    summary.to_csv(config.out_dir / 'outer_fold_summary.csv')

    print('\nPer-AOI held-out performance:\n', fold_results.drop(columns='best_parameters').round(3).to_string())
    print('\nSummary across held-out AOIs:\n', summary.round(3).to_string())

    orchestration.fit_final_model(balanced_samples, config)


if __name__ == '__main__':
    arguments = parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    
    aoi_entries = json.loads(arguments.aoi_json.read_text())
    aois = [AOI(**{**entry, 'image_path': Path(entry['image_path']), 'labels_path': Path(entry['labels_path']) if "labels_path" in entry else None}) for entry in aoi_entries]

    config_params = {
        'model_name': arguments.model, 
        'inner_scheme': arguments.inner,
        'auto_generate_labels': arguments.auto_generate_labels,
        'land_cover_path': arguments.land_cover_path,
        'mangrove_raster_path': arguments.mangrove_raster_path,
        'chunk_size_pixels': arguments.chunk_size_pixels
    }
    if hasattr(arguments, 'out_dir'):
        config_params['out_dir'] = arguments.output_directory

    main(aois, Config(**config_params))