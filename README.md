# MLMNet

[![Static Badge](https://img.shields.io/badge/building-pass-green?style=flat-square)](https://github.com/RuiminHuang/MLMNet)
[![Static Badge](https://img.shields.io/badge/language-Python-blue?style=flat-square)](https://www.python.org/)
[![Static Badge](https://img.shields.io/badge/framework-PyTorch-blue?style=flat-square)](https://pytorch.org/)
[![Static Badge](https://img.shields.io/badge/license-Apache2.0-blue?style=flat-square)](./LICENSE)
[![Static Badge](https://visitor-badge.laobi.icu/badge?page_id=RuiminHuang.MLMNet)](https://github.com/RuiminHuang/MLMNet)

The official implementation of the paper "Motion-Aware Long-Term Memory Network for Fast-Moving Infrared Small Target Detection" in PyTorch.

> This repository provides **clean and readable** code.

## Contents

- [:sparkles: 1. Introduction](#sparkles-1-introduction)
- [:building_construction: 2. The Network](#building_construction-2-the-network)
  - [:repeat: 2.1 Overall Pipeline](#repeat-21-overall-pipeline)
  - [:jigsaw: 2.2 Core Module](#jigsaw-22-core-module)
- [:rocket: 3. Installation](#rocket-3-installation)
- [:bar_chart: 4. Dataset Preparation](#bar_chart-4-dataset-preparation)
  - [:link: 4.1 Datasets Link](#link-41-datasets-link)
  - [:file_folder: 4.2 File Structure](#file_folder-42-file-structure)
- [:fire: 5. Train](#fire-5-train)
- [:dart: 6. Test](#dart-6-test)
- [:trophy: 7. Benchmark and Model Zoo](#trophy-7-benchmark-and-model-zoo)
  - [:chart_with_upwards_trend: 7.1 Quantitative Results](#chart_with_upwards_trend-71-quantitative-results)
  - [:framed_picture: 7.2 Qualitative Results](#framed_picture-72-qualitative-results)
  - [:package: 7.3 Model Zoo](#package-73-model-zoo)
- [:bookmark_tabs: 8. Citation](#bookmark_tabs-8-citation)
- [:star2: 9. Star History](#star2-9-star-history)
- [:email: 10. Contact](#email-10-contact)

---

## :sparkles: 1. Introduction

<div align="center">
  <img src="./figures/fast-moving.jpg" width="500" alt="Figure1">
</div>
Target trajectories in three sequences from each of the NUDT-MIRSDT and MIST datasets, where dots mark per-frame target positions. NUDT-MIRSDT targets move slowly, like small low-altitude UAVs, so their dots overlap. MIST targets move faster, like fighter jets, tracing long trajectories in fast-moving sequences.

<div align="center">
  <img src="./figures/ours.jpg" width="500" alt="Figure2">
</div>
Temporal coverage of different schemes on three MIST dataset sequences, where dots mark the target positions in all frames. The single-frame scheme uses only the current frame, and the multi-frame scheme uses a short window covering a small part of the trajectory. Our scheme extends this window with a long-term memory (white curve).

<div align="center">
  <img src="./figures/radar-mist.jpg" width="500" alt="Figure3">
</div>
Comprehensive evaluation on MIST Dataset.

<div align="center">
  <img src="./figures/radar-mist-hard.jpg" width="500" alt="Figure4">
</div>
Comprehensive evaluation on MIST-Hard Dataset.

<div align="center">
  <img src="./figures/radar-nudt-mirsdt.jpg" width="500" alt="Figure5">
</div>
Comprehensive evaluation on NUDT-MIRSDT Dataset.


## :building_construction: 2. The Network

### :repeat: 2.1 Overall Pipeline
![architecture](./figures/architecture.jpg)
Overall architecture of the proposed network. At every neck level, the long-term branch retrieves historical features from the memory bank via motion-guided memory retrieval (MGMR), the short-term branch aligns the $T$ frame features to the current frame via shift-augmented neighborhood attention (SANA), and gated long--short-term fusion (GLSF) merges the two branches. Level 4 is magnified as an example. $\mathbf{O}_1$ is the final prediction.

### :jigsaw: 2.2 Core Module
![mgmr](./figures/mgmr.jpg)
Structure of MGMR. The motion feature is the absolute difference between the current feature and each memory. The similarity between the query and the motion-derived keys is added to the motion score. The top-$k$ memories at each position are selected from the summed scores. Their values are summed with the softmax weights into the retrieved context.

![sana](./figures/sana.jpg)
Structure of SANA. The reference feature is split into eight channel groups, shifted by $s$ pixels in eight directions, and fused with the unshifted feature into the augmented feature. Neighborhood attention with $w \times w$ windows ($w = 3, 5, 7$) queries the augmented feature with the current feature, and a residual block fuses the outputs with the reference feature.

![sana](./figures/glsf.jpg)
Structure of GLSF. A gate is predicted from the short-term feature and the retrieved context. The retrieved context is refined, multiplied by this gate, and added to the short-term feature to form the fused feature.

![sana](./figures/mms.jpg)
Schematic of  our sampling strategy. MMS maintains consecutive streams on each GPU for parallel memory construction, resetting memories at chunk boundaries.



## :rocket: 3. Installation

* Step 1. Clone the repository

```shell
git clone git@github.com:RuiminHuang/MLMNet.git
cd MLMNet
```

* Step 2. Create environment and install dependencies

```shell
conda create --name MLMNet python=3.8.20
conda activate MLMNet
pip install -r requirements.txt
```


## :bar_chart: 4. Dataset Preparation


### :link: 4.1 Datasets Link
The datasets used in this project and the dataset split files can be downloaded from the following links:

* MIST Dataset
  * [Google Drive](https://drive.google.com/file/d/1jJabpOzmuLgxa52V1dtBuXv5-RpKNiSn/view?usp=sharing)
  

* NUDT-MIRSDT Dataset
  * [Baidu Netdisk](https://pan.baidu.com/s/1pSN350eurMafLiHBQBnrPA?pwd=5whn)
  * [Google Drive](https://drive.google.com/file/d/1mjFJmsaNoLhALaaL1_3N4qpAPCiBCqXy/view?usp=sharing)



### :file_folder: 4.2 File Structure

```shell
|- datasets
    |-MIST
        |-image
            |-1
                |000.png
                |001.png
                |002.png
                ......
            |-2
                |000.png
                |001.png
                |002.png
                ......
            ......
        |-mask
            |-1
                |000.png
                |001.png
                |002.png
                ......
            |-2
                |000.png
                |001.png
                |002.png
                ......
            ......
    |-NUDT-MIRSDT
```


Before running the code, make sure to update the dataset path in the config file:

<div align="center">
  <img src="./figures/datasets_path.jpg" width="500" alt="Figure6">
</div>

## :fire: 5. Train

> For convenience, you can directly test the model with our pre-trained weights from the [Model Zoo](#package-73-model-zoo).


Train with 2 GPUs (DDP). Set `dataset.root` in the config file to your dataset path first.

**MIST**

```shell
python -m torch.distributed.run --nproc_per_node=2 --master_port=29610 train.py \
  --config configs/train_MLMNet_MIST.yaml \
  --gpu_ids 0,1 \
  --DataParallel False
```

**NUDT-MIRSDT**

```shell
python -m torch.distributed.run --nproc_per_node=2 --master_port=29611 train.py \
  --config configs/train_MLMNet_NUDTMIRSDT.yaml \
  --gpu_ids 0,1 \
  --DataParallel False \
```

Logs and checkpoints are saved to `logs/<exp_name>/<timestamp>/`.


## :dart: 6. Test

> For convenience, you can directly test the model with our pre-trained weights from the [Model Zoo](#package-73-model-zoo).


Test with a single GPU. Set `dataset.root` and `test.checkpoint` in the config file first.

**MIST**

```shell
python test.py \
  --config configs/test_MLMNet_MIST.yaml \
  --gpu_ids 0 \
  --DataParallel False
```

**NUDT-MIRSDT**

```shell
python test.py \
  --config configs/test_MLMNet_NUDTMIRSDT.yaml \
  --gpu_ids 0 \
  --DataParallel False
```

Metrics (`all_metrics.mat`, `hard_metrics.mat`) and predicted masks (`pred_vis/`) are saved to `test.exp_root`.



## :trophy: 7. Benchmark and Model Zoo

### :chart_with_upwards_trend: 7.1 Quantitative Results

* MLMNet

| Datasets      | mIoU (x10(-2)) | nIoU (x10(-2)) | Pd (x10(-2))|  Fa (x10(-6))|
|:-------------:|:--------------:|:--------------:|:-----------:|:------------:|
| MIST          |71.91           |67.61           |93.92        |3.40          |
| MIST-Hard     |63.06           |54.98           |89.94        |4.97          |
| NUDT-MIRSDT   |87.01           |73.10           |99.60        |2.25          |


### :framed_picture: 7.2 Qualitative Results


<div align="center">
  <img src="./figures/visual.jpg" width="500" alt="Figure7">
</div>
2D visualization of detection results on representative frames from MIST (first eight rows) and NUDT-MIRSDT (last row). Speed is the target displacement in pixels per frame. Blue, yellow, and red circles denote correct detections, missed detections, and false alarms, respectively.



### :package: 7.3 Model Zoo

TensorBoard logs, train logs, test logs, pre-trained weights, and test results are available on [Google Drive](https://drive.google.com/file/d/1uHqbQE5W6Iw9bF12xaIiQtLdyOLjxDsV/view?usp=sharing). Just download and unzip it to the [logs path](./logs/).

## :bookmark_tabs: 8. Citation

If you find this repository useful for your research, please consider citing our paper using the following BibTeX entry.

```bibtex
@article{huang2026motion,
  title={Motion-Aware Long-Term Memory Network for Fast-Moving Infrared Small Target Detection},
  author={Huang, Ruimin and Huang, Jun and Ma, Yong and Fan, Fan and Zhu, Yiming},
  journal={xxxx},
  volume={xx},
  pages={x--xx},
  year={xxxx},
  publisher={xxxx}
}
```

## :star2: 9. Star History

If you find this repository useful for your research, please consider giving it a star.

## :email: 10. Contact

If you have any questions about MLMNet, please feel free to open an issue, email us at [huang_ruimin@whu.edu.cn](mailto:huang_ruimin@whu.edu.cn), or contact us on WeChat at [vivid-isotope](./figures/vivid-isotope.jpg).
