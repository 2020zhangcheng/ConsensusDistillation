# PV-Ground: 3D Visual Grounding on ScanRefer

3D visual grounding on ScanRefer: given a 50k-point indoor cloud and a natural
language description, predict the 3D bounding box of the referred object.
This repository is a thin setup of [PV-Ground](https://github.com/AaNnWwTt/PV-Ground):
1024 FPS seed keypoints, a single forward pass, no extra sampling.

---

## 1. Installation

```bash
conda create -n 3dgrounding python=3.12 -y
conda activate 3dgrounding

pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu126
pip install numpy scipy plyfile open3d matplotlib tqdm easydict pyyaml \
            transformers==4.44.2 tokenizers ipdb

# CUDA operators
cd pointnet2   && python setup.py install && cd ..
cd segmentator && python setup.py install && cd ..
```

## 2. Data and pretrained model

* **Data**: follow the official
  [PV-Ground README](https://github.com/AaNnWwTt/PV-Ground/blob/main/README.md)
  to prepare ScanNet + ScanRefer and put everything under `./data/`.
* **Pretrained weights**: download `PV-Ground_ScanRefer_single.pth` from
  [HuggingFace](https://huggingface.co/AaNnWwTt/PV-Ground) and place it at
  `./data/PV-Ground_ScanRefer_single.pth`.

## 3. Inference

**Baseline (1024 keypoints)**

```bash
bash tools/test_scanrefer_single.sh
```

## 4. Acknowledgement

Built upon [PV-Ground](https://github.com/AaNnWwTt/PV-Ground),
[BUTD-DETR](https://github.com/nickgkan/butd-detr) and
[Group-Free-3D](https://github.com/zeliu98/Group-Free-3D).
