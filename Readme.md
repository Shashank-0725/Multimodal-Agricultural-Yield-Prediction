# Multimodal Crop Yield Prediction and Extreme Weather Analysis (CropNet)

## Project Overview

This project builds a **multimodal machine learning pipeline** to predict crop yield and analyze extreme weather conditions using satellite imagery and meteorological data from the CropNet dataset.

The pipeline combines:

* Sentinel-2 satellite imagery (vegetation information)
* WRF-HRRR weather data (meteorological variables)
* USDA crop yield data (ground truth yield)

These datasets are merged at the **county-year level** to create a multimodal dataset used for machine learning models.

The project includes:

* Satellite vegetation index extraction (VARI)
* Seasonal weather aggregation
* Multimodal dataset creation
* Yield prediction using neural networks
* Extreme weather classification
* Model evaluation and visualization

---

## Dataset – CropNet

The project uses the **CropNet dataset**, which contains:

* Sentinel-2 satellite imagery stored as H5 files
* WRF-HRRR weather data stored as CSV files
* USDA crop yield data per county

CropNet dataset access (shared drive):
https://drive.google.com/drive/folders/1Js98GAxf1LeAUTxP1JMZZIrKvyJStDgz

The full dataset size is approximately **2.6 TB**, so preprocessing and caching were required.

---

## Multimodal Data Sources

The multimodal dataset combines three sources:

| Data Source        | Description                                              |
| ------------------ | -------------------------------------------------------- |
| Sentinel-2 Imagery | Used to compute vegetation index (VARI)                  |
| WRF-HRRR Weather   | Temperature, precipitation, wind, vapor pressure deficit |
| USDA Yield Data    | County-level crop yield                                  |

These datasets were merged using **County FIPS code and Year**.

---

## Data Processing Pipeline

The data pipeline consists of the following steps:

1. Load Sentinel-2 satellite imagery (H5 files)
2. Compute vegetation index (VARI)
3. Load weather data and aggregate growing season features
4. Load USDA crop yield data
5. Merge satellite, weather, and yield data per county-year
6. Cache processed dataset as Parquet files
7. Train machine learning models
8. Evaluate and visualize results

Pipeline diagram:

```
Sentinel-2 Satellite Imagery → VARI Index
WRF-HRRR Weather Data → Seasonal Weather Features
USDA Yield Data → Crop Yield

        ↓ Merge by County-Year

Multimodal Dataset (Weather + VARI + Yield)

        ↓

Yield Prediction Neural Network

        ↓

Extreme Weather Classification Model

        ↓

Evaluation & Visualization
```

---

## VARI Feature Extraction

The **Visible Atmospherically Resistant Index (VARI)** was computed from Sentinel-2 RGB bands:

```
VARI = (G - R) / (G + R - B + 1e-6)
```

For each county and year:

* VARI was computed for each satellite image
* Values were averaged across the growing season
* Final VARI value stored per county-year

---

## Weather Feature Engineering

Weather data from WRF-HRRR dataset was processed as follows:

* Data filtered for **May–September (growing season)**
* Weather variables averaged per **county-year**
* Variables include:

  * Max Temperature
  * Precipitation
  * Wind Speed
  * Vapor Pressure Deficit
  * Other meteorological variables

---

## Dataset Caching (Parquet)

Because the CropNet dataset is extremely large (~2.6 TB), satellite imagery processing is very slow.

To speed up model training:

* VARI and weather features were merged with yield data
* Dataset saved as **Parquet cache files per state**
* States used:

  * Iowa (IA)
  * Illinois (IL)

These cached files were then used for model training.

---

## Yield Prediction Model

A neural network (**YieldNet**) was used to predict crop yield using multimodal features.

Model architecture:

* Fully connected neural network
* Input: Weather features + VARI
* Hidden layers: 128 → 64
* Output: Yield (normalized)
* Loss: Mean Squared Error
* Optimizer: Adam
* Cross-validation: GroupKFold by county (FIPS)

Target variable was **state-normalized yield** to account for regional yield differences.

---

## Extreme Weather Classification

Extreme weather events were defined using percentile thresholds per county:

Extreme conditions include:

* High temperature (> 90th percentile)
* Heavy precipitation (> 90th percentile)
* Drought (< 10th percentile precipitation)
* High wind speed (> 90th percentile)
* High vapor pressure deficit (> 90th percentile)

A neural network (**ExtremeNet**) was trained to classify whether a county-year experienced extreme weather.

---

## Results

### Yield Prediction Model

| Metric           | Value      |
| ---------------- | ---------- |
| Cross Validation | GroupKFold |
| Mean R²          | **0.723**  |
| States           | IA, IL     |
| Years            | 2017–2022  |

### Extreme Weather Model

| Metric   | Value     |
| -------- | --------- |
| ROC AUC  | **0.955** |
| F1 Score | **0.910** |
| Accuracy | **0.898** |

These results show that combining **satellite vegetation indices and weather data improves crop yield prediction and allows identification of extreme weather conditions.**

---

## Visualizations

The project generates the following evaluation plots:

* Actual vs Predicted Yield
* Residual Plot
* Cross-Validation R² per Fold
* ROC Curve (Extreme Weather)
* Confusion Matrix
* Classification Metrics Bar Chart

These plots are stored in the `reports/` directory.

---

## Project Structure

```
Multimodal_Agriculture_Yield/
│
├── data/
│   └── processed/
│       ├── base_IA.parquet
│       ├── base_IL.parquet
│
├── src/
│   ├── build_cache.py
│   ├── models.py
│   ├── train_yield_model.py
│   ├── train_extreme_model.py
│   ├── evaluate_models.py
│
├── models/
├── reports/
├── notebooks/
├── README.md
├── requirements.txt
└── .gitignore
```

---

## How to Run

Run the project pipeline in the following order:

```
python src/build_cache.py
python src/train_yield_model.py
python src/train_extreme_model.py
python src/evaluate_models.py
```

---

## Limitations

* Feature scaling was applied globally rather than inside each cross-validation fold.
* Extreme weather labels were defined using percentile thresholds of weather variables.
* Satellite VARI values were averaged across entire county regions without crop masks.
* Dataset spans only 6 years (2017–2022), limiting long-term climate analysis.
* Satellite imagery resolution and crop masking could be improved.

---

## Future Work

* Use time-based cross-validation instead of GroupKFold
* Include more states from CropNet dataset
* Use NDVI or additional vegetation indices
* Apply cropland masks to satellite imagery
* Use CNN/Transformer models on satellite imagery
* Predict future extreme weather events
* Perform yield forecasting instead of yield estimation

---

## References

* CropNet Dataset
* Sentinel-2 Satellite Imagery
* WRF-HRRR Weather Dataset
* USDA Crop Yield Dataset
* Scikit-Learn
* PyTorch

```
```
