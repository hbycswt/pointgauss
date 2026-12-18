# PointGauss: Point Cloud-Guided Multi-Object Segmentation for Gaussian Splatting

[![arXiv](https://img.shields.io/badge/arXiv-2508.00259-b31b1b.svg)](https://arxiv.org/pdf/2508.00259)
[![Hugging Face Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-SplatSeg--360-FFD21E.svg)](https://huggingface.co/datasets/hbycswt/PointGauss)
[![DesktopObjects-360](https://img.shields.io/badge/Harvard%20Dataverse-DesktopObjects--360-1f4e79.svg)](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/OEVWCD)

**Wentao Sun**, **Yiping Chen**, **John S. Zelek**, **Jonathan Li**

This repository is the official implementation of **[PointGauss: Point Cloud-Guided Multi-Object Segmentation for Gaussian Splatting](https://arxiv.org/pdf/2508.00259)**.

PointGauss is a unified, 3D-native framework for semantic parsing and multi-object instance segmentation directly on 3D Gaussian Splatting (3DGS) primitives. By treating Gaussian primitives as unstructured point sets and leveraging Point Transformer V3 (PTv3) with spatially-constrained contextual localization and geometry-aware splatting projection, PointGauss supports both **interactive instance segmentation** and **automatic semantic segmentation** across macro-scale urban scenes, meso-scale road vehicles, and micro-scale indoor objects.

### Framework Overview
![PointGauss Architecture](./assets/structure.png)

---

## SplatSeg-360 Benchmark & Dataset Download

We introduce **SplatSeg-360**, a cross-scale 3DGS segmentation benchmark comprising **32 scenes** with full 360° coverage and natively aligned 2D–3D masks across four sub-datasets: **Residence360**, **Campus360**, **Vehicles360**, and **DesktopObjects-360**.

![SplatSeg-360 Benchmark Overview](./assets/teaser.png)

| Sub-dataset | Scale | Task | Scenes | Views | Download |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **Residence360** | Macro (Urban) | Building instances | 5 | 389 | [Hugging Face (`Residence360.zip`, 2.92 GB)](https://huggingface.co/datasets/hbycswt/PointGauss) |
| **Campus360** | Macro (Urban) | Building semantics | 11 | 668 | [Hugging Face (`Campus360.zip`, 6.16 GB)](https://huggingface.co/datasets/hbycswt/PointGauss) |
| **Vehicles360** | Meso (Road) | Vehicle instances | 10 | 1,967 | [Hugging Face (`Vehicles360.zip`, 1.98 GB)](https://huggingface.co/datasets/hbycswt/PointGauss) |
| **DesktopObjects-360** | Micro (Indoor) | Tabletop instances | 6 | 3,364 | [Harvard Dataverse (`doi:10.7910/DVN/OEVWCD`)](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/OEVWCD) |

### 1. SplatSeg-360 (`Residence360`, `Campus360`, `Vehicles360`) — Hugging Face
The three outdoor sub-datasets (**Residence360**, **Campus360**, and **Vehicles360**, totaling 26 scenes, 3,024 registered views, and 15M+ labeled Gaussian primitives with COLMAP cameras, labeled Gaussian PLY models, and aligned 2D masks) are hosted on Hugging Face:

- **Dataset Page:** https://huggingface.co/datasets/hbycswt/PointGauss
- **Archives:** `Campus360.zip`, `Vehicles360.zip`, and `Residence360.zip`

Download the archives of interest from Hugging Face, extract them with a ZIP64-capable extractor, and place them into the `data/` folder. (Each extracted archive includes `preview.html` for offline inspection and `verify.py` for integrity checking; please refer to the [Hugging Face dataset card](https://huggingface.co/datasets/hbycswt/PointGauss) for upstream attribution and license terms.)

### 2. DesktopObjects-360 — Harvard Dataverse
Please download the DesktopObjects-360 (https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/OEVWCD) and unzip it. Put the whole datasets into the data/ folder.

---

## Requirements (The completed code will come soon)
(Recommendation)
CUDA: >= 11.8
PyTorch: >= 2.1.0

## Environment
To install requirements:

```setup
conda env create --file environment.yml
conda activate pointgauss
conda install ninja -y
conda install h5py pyyaml
conda install sharedarray tensorboard tensorboardx yapf addict einops scipy plyfile termcolor timm
conda install pytorch-cluster pytorch-scatter pytorch-sparse
pip install torch-geometric
git clone https://github.com/Pointcept/Pointcept.git
cd Pointcept/libs/pointops
python setup.py install
cd ../../../
pip install spconv-cu118
```


## Data Prepare
Please download the DesktioObjects-360 datasets,
Unzup PointCloud.7z Then put point cloud data in /data/points
Use the following command to generate train.h5 and test.h5
```data
python prepare_data.py
```
Then put train.h5 and test.h5 into /data/


## Point Cloud Model Training

To train the point cloud segmentation model(s) in the paper, run this command:

```train
python train_ptv3.py --grid_size 0.02 --cfg ptv3.yaml
```
arguments:
--data_channel : Which channel(s) are used to train


## 3D mask and evaluation
Put the pretrained gaussian model into 'data/3dgs'
To predict gaussian model's 3D mask, run this command: 

```eval
python train_ptv3.py --grid_size 0.02 --cfg ptv3.yaml --n_clicks 20 --testscene --model /checkpoints/ptv3isg.pth
```
arguments:
--n_clicks : the number of clicks used in objects

After getting the annotated gaussian model in outputs/ folder,
replace the original gaussian model in '/output/' with this annotated gaussian model

## Generate multi-objects multi-view consistent segmentation masks 

The completed algorithm will come soon.

---

## Results
To evaluat the performance, run this command:
```eval
python eval_metrics.py
```

### Qualitative Comparisons

#### Residence360 & Vehicles360 (Cross-View & 3D Consistency)
![Residence360 and Vehicles360 Comparison](./assets/compare_urban_vehicle.png)

#### Campus360 (Large-Scale Automatic Semantic Segmentation)
![Campus360 Automatic Semantic Segmentation](./assets/campus_semantic.png)

#### DesktopObjects-360 (Tabletop Multi-Object Instance Segmentation)
![DesktopObjects360 Comparison](./assets/compare.png)

### Quantitative Performance

#### DesktopObjects-360 (Instance Segmentation)

| Model | Desk. 1 (3D / 2D / OA) | Desk. 2 (3D / 2D / OA) | Desk. 3 (3D / 2D / OA) |
| :--- | :---: | :---: | :---: |
| **PointGauss** | 69.40% / 84.33% / 95.90% | 82.46% / 86.91% / 96.67% | 73.38% / 85.85% / 94.54% |

| Model | Desk. 4 (3D / 2D / OA) | Desk. 5 (3D / 2D / OA) | Desk. 6 (3D / 2D / OA) |
| :--- | :---: | :---: | :---: |
| **PointGauss** | 78.05% / 89.36% / 97.68% | 80.94% / 85.55% / 96.76% | 77.67% / 91.12% / 99.31% |

---

## Citation

If you find **PointGauss** or the **SplatSeg-360** benchmark helpful for your research, please consider citing our paper:

```bibtex
@article{sun2026pointgauss,
  title={PointGauss: Point Cloud-Guided Multi-Object Segmentation for Gaussian Splatting},
  author={Sun, Wentao and Chen, Yiping and Zelek, John S. and Li, Jonathan},
  journal={arXiv preprint arXiv:2508.00259},
  year={2026},
  url={https://arxiv.org/abs/2508.00259}
}
```
