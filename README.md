# ConsensusDistillation: Symmetry-Equivariant Multi-View Consensus for 3D Visual Grounding

Built upon single-stage [PV-Ground](https://github.com/AaNnWwTt/PV-Ground), this repository implements symmetry-equivariant multi-view consensus distillation (`L_mask + L_lang + L_box`) for **ScanRefer** and **NR3D** with zero extra inference overhead.

---

## 1. Installation

1. Create environment and install dependencies:
```bash
conda create -n 3dgrounding python=3.12 -y
conda activate 3dgrounding

pip install torch torchvision
pip install numpy scipy plyfile tqdm easydict pyyaml transformers termcolor tensorboardX einops six spacy
python -m spacy download en_core_web_sm
```

2. Build custom CUDA operators (obtain `pointnet2/` from [PV-Ground](https://github.com/AaNnWwTt/PV-Ground)):
```bash
cd pointnet2
pip install . --no-build-isolation
cd ..
```

3. Install `spconv` and [OpenPCDet](https://github.com/open-mmlab/OpenPCDet):
```bash
pip install spconv-cu124
git clone https://github.com/open-mmlab/OpenPCDet.git
cd OpenPCDet
pip install -e . --no-build-isolation
cd ..
```

---

## 2. Data Preparation & Pretrained Weights

Organize all datasets, `roberta-base`, and pretrained checkpoints under `./data/`:

```text
data/
├── train_v3scans.pkl
├── val_v3scans.pkl
├── meta_data/
├── ScanRefer/
│   ├── ScanRefer_filtered_train.json
│   ├── ScanRefer_filtered_val.json
│   └── ...
├── ReferIt3D/
│   └── nr3d.csv
├── superpoints/
├── roberta-base/
├── PV-Ground_ScanRefer_single.pth
└── PV-Ground_NR3D_single.pth
```

- **Data & `roberta-base`**: Follow the [official PV-Ground README](https://github.com/AaNnWwTt/PV-Ground/blob/main/README.md) to prepare ScanNet (`Pack_scan_files.py`), ScanRefer, NR3D, `superpoints/` (`superpoint_maker.py`), and `roberta-base/`, then place them under `./data/`.
- **Pretrained weights**: Download the official single-stage pretrained checkpoints (`PV-Ground_ScanRefer_single.pth`, `PV-Ground_NR3D_single.pth`) from the [official PV-Ground repository](https://github.com/AaNnWwTt/PV-Ground) ([HuggingFace](https://huggingface.co/AaNnWwTt/PV-Ground)) and put them under `./data/`.

---

## 3. Training

- **ScanRefer** (dual-view symmetry-equivariant `mask_lang` consensus fine-tuning):
```bash
CUDA_VISIBLE_DEVICES=0 EXP=PVGround_masklangbox_6ep \
INIT_CKPT=./data/PV-Ground_ScanRefer_single.pth \
BATCH_SIZE=8 MAX_EPOCH=6 VAL_FREQ=1 SAVE_FREQ=1 \
DUAL_VIEW=1 CONS_TYPE=mask_lang LANG_TARGET_ONLY=1 \
W_MASK_CONS=0.3 W_LANG_CONS=0.25 W_BOX_CONS=0.5 \
bash tools/train_scanrefer_single.sh
```

- **NR3D**:
```bash
CUDA_VISIBLE_DEVICES=0 EXP=PVGround_nr3d_masklangbox_6ep \
INIT_CKPT=./data/PV-Ground_NR3D_single.pth \
BATCH_SIZE=8 MAX_EPOCH=6 \
DUAL_VIEW=1 LANG_TARGET_ONLY=1 \
W_MASK_CONS=0.3 W_LANG_CONS=0.25 W_BOX_CONS=0.5 \
bash tools/train_nr3d.sh
```

---

## 4. Evaluation

- **ScanRefer**:
```bash
bash tools/test_scanrefer_single.sh
```
Or evaluate a custom checkpoint:
```bash
EXTRA_ARGS="--checkpoint_path ./logs/scanrefer/<exp>/<ts>/ckpt_epoch_5.pth --batch_size 8" \
bash tools/test_scanrefer_single.sh
```

- **NR3D**:
```bash
EXTRA_ARGS="--dataset nr3d --test_dataset nr3d --checkpoint_path ./data/PV-Ground_NR3D_single.pth --batch_size 8" \
bash tools/test_scanrefer_single.sh
```

---

## 5. Acknowledgements

Built upon [PV-Ground](https://github.com/AaNnWwTt/PV-Ground), [EDA](https://github.com/yanmin-wu/EDA), [MCLN](https://github.com/qzp2018/MCLN), [BUTD-DETR](https://github.com/nickgkan/butd_detr), and [OpenPCDet](https://github.com/open-mmlab/OpenPCDet).
