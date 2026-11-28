# SAR Flood Detection — Ksar El Kébir, Morocco

### Flood Mapping Using Sentinel-1 SAR Imagery and Deep Learning

## 1. Project Overview

This academic project explores flood detection using Sentinel-1 Synthetic Aperture Radar (SAR) imagery and a U-Net deep learning model.

The study focuses on **Ksar El Kébir, Morocco**, with the objective of identifying potentially flooded areas and visualizing the classification results in QGIS.

## 2. Objectives

- Explore Sentinel-1 VV and VH radar data.
- Prepare SAR imagery and reference segmentation masks.
- Build and evaluate a U-Net segmentation model using PyTorch.
- Generate a georeferenced flood-classification raster.
- Produce a thematic flood map using QGIS.

## 3. Technologies

- Python and Jupyter Notebook
- PyTorch
- NumPy and Matplotlib
- Rasterio
- QGIS
- Git and GitHub

## 4. Methodology

The project follows these main steps:

1. **Data exploration:** examination of SAR backscatter images and reference masks.
2. **Preprocessing:** preparation and normalization of VV/VH image patches.
3. **Dataset splitting:** spatial separation into training, validation and test sets to reduce spatial information leakage.
4. **Model development:** implementation of a U-Net convolutional neural network.
5. **Model evaluation:** computation of IoU, Dice score, precision and recall.
6. **Flood mapping:** production of a GeoTIFF raster and cartographic visualization in QGIS.

## 5. Model Evaluation

The saved evaluation of the selected U-Net model on eight test patches, using a probability threshold of 0.70, reports:

| Metric | Result |
|---|---:|
| Intersection over Union (IoU) | 96.45% |
| Dice / F1-score | 98.19% |
| Precision | 96.48% |
| Recall | 99.97% |

These metrics describe performance on the selected test subset and should not be interpreted as proof of equivalent performance on other flood events or geographic regions.

## 6. Flood Detection Map

![Flood Detection Map — Ksar El Kébir](outputs/maps/ksar_el_kebir_flood_map.png)

The final map is available as:


- [PNG Map](outputs/maps/ksar_el_kebir_flood_map.png)
- [GeoTIFF Classification](outputs/maps/flood_detection_map.tif)
- [QGIS Project](SAR_Flood_Detection.qgz)

**Classification and cartographic results:** The flood classification GeoTIFF and the final PNG map were generated using a probability threshold of **0.70**, consistent with the threshold used for model evaluation.

The map represents predictions across the study-area patches, whereas the reported IoU and Dice scores were calculated only on the held-out test subset. The mapped zones are therefore considered potentially flooded areas and have not been independently validated in the field.

## 7. Repository Structure

```text

SAR_Flood_Detection/
│
├── README.md
├── .gitignore
├── SAR_Flood_Detection.qgz
│
├── notebooks/
│   └── SAR_Flood_Detection_notebook_propre.ipynb
│
├── src/
│   ├── finaliser_cartographie.py
│   └── carte_style_premiere_centree.py
│
└── outputs/
    ├── maps/
    │   ├── flood_detection_map.tif
    │   └── ksar_el_kebir_flood_map.png
    │
    └── models/
        ├── unet_best.pth
        └── unet_final_ksar_el_kebir.pth

```
