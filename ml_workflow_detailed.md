```mermaid
flowchart TD
    subgraph INPUTS["Inputs"]
        IMG["PlanetScope 4-band images<br/>one per AOI, 5 AOIs"]
        POLY["Route A - hand-drawn<br/>labelled polygons, 1 or 0"]
        REF["Route B - reference datasets<br/>vector land cover + raster mangrove extent"]
    end

    subgraph PREP["1. Per-AOI preparation - prepare_data"]
        LOAD["load_image<br/>scale to reflectance, check metric CRS"]
        FEAT["build_features<br/>bands, indices, ratios, brightness,<br/>local texture, optional per-scene z-score"]

        subgraph ROUTEA["Route A - hand-drawn labels"]
            RASTER["rasterize_labels<br/>burn polygons onto the image grid"]
            SAMPLEA["sample_aoi<br/>random labelled pixels"]
        end

        subgraph ROUTEB["Route B - auto-generated labels"]
            LABRAST["build_label_raster_from_datasets<br/>mangrove = land cover union raster<br/>negative = land cover negatives minus mangrove<br/>erode class edges"]
            POINTS["generate_points<br/>target density, minimum spacing<br/>saved as GeoPackage for QGIS check"]
            SAMPLEB["sample_aoi_from_points<br/>look up features at each point"]
        end

        TABLES["Two sample tables per AOI<br/>balanced_samples - equal pixels per class, for training<br/>natural_samples - true class mix, for testing"]
        BLOCKS["assign_blocks<br/>spatial block IDs + AOI-separated coordinates"]
    end

    subgraph OUTER["2. Outer loop - leave-one-AOI-out, repeated for each AOI"]
        HOLD["Hold out one AOI as TEST<br/>train on balanced samples of the other 4<br/>test AOI never used for tuning, threshold or scaling"]

        subgraph INNER["Inner loop - training AOIs only"]
            SPLITS["make_inner_splits<br/>leave-one-AOI-out, or block k-fold with buffer"]
            TUNE["tune_model<br/>randomized hyperparameter search<br/>scored on spatially separated folds"]
            OOF["out_of_fold_probabilities<br/>predictions on every validation fold"]
            THR["pick_threshold<br/>threshold that maximises MCC"]
        end

        SCORE["Score on held-out AOI natural samples<br/>compute_metrics - F1, IoU, MCC, ROC AUC, PR AUC<br/>block bootstrap 95% intervals"]
        MAPS["predict_probability_raster + write_maps<br/>held-out probability and class GeoTIFFs"]
    end

    subgraph REPORT["3. Honest performance estimate"]
        COLLECT["Collect the 5 outer-fold results"]
        SUMMARY["summarize_results<br/>mean, std, min, max, worst AOI"]
        CSVS["outer_fold_results.csv<br/>outer_fold_summary.csv"]
    end

    subgraph FINAL["4. Final model for new scenes"]
        FIT["fit_final_model<br/>same inner recipe on ALL 5 AOIs"]
        MODEL["final_model.joblib<br/>model, threshold, feature list"]
    end

    IMG --> LOAD --> FEAT
    POLY --> RASTER --> SAMPLEA --> TABLES
    REF --> LABRAST --> POINTS --> SAMPLEB --> TABLES
    FEAT --> SAMPLEA
    FEAT --> SAMPLEB
    LOAD --> RASTER
    LOAD --> LABRAST
    TABLES --> BLOCKS
    BLOCKS --> HOLD
    HOLD --> SPLITS --> TUNE --> OOF --> THR
    THR --> SCORE --> MAPS
    MAPS -. next test AOI .-> HOLD
    MAPS --> COLLECT --> SUMMARY --> CSVS
    BLOCKS -.-> FIT --> MODEL
    SUMMARY -. validates the recipe used by .-> FIT

    classDef input fill:#e5e7eb,stroke:#6b7280,color:#111827
    classDef prep fill:#dbeafe,stroke:#2563eb,color:#111827
    classDef labels fill:#ccfbf1,stroke:#0d9488,color:#111827
    classDef validation fill:#ede9fe,stroke:#7c3aed,color:#111827
    classDef output fill:#dcfce7,stroke:#16a34a,color:#111827

    class IMG,POLY,REF input
    class LOAD,FEAT,TABLES,BLOCKS prep
    class RASTER,SAMPLEA,LABRAST,POINTS,SAMPLEB labels
    class HOLD,SPLITS,TUNE,OOF,THR,SCORE,FIT validation
    class MAPS,COLLECT,SUMMARY,CSVS,MODEL output
```