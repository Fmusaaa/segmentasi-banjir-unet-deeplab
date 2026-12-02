# Segmentasi Area Banjir — U-Net vs DeepLabV3+

Perbandingan dua arsitektur segmentasi semantik untuk memisahkan **2 label: banjir vs latar** pada dataset publik
*Flood Area Segmentation* (Kaggle, 290 foto + mask manual), dengan baseline klasik (tanpa deep learning) dan ablasi
transfer learning.

## Desain eksperimen

| Komponen | Pilihan | Alasan |
|---|---|---|
| Dataset | Flood Area Segmentation (faizalkarim, Kaggle) | Publik, mask piksel manual, 2 label |
| Pembagian | **5-fold cross-validation** berstrata proporsi banjir (seed 42) | 290 foto terlalu sedikit untuk satu split; setiap foto diuji tepat sekali |
| Early stopping | 15% data latih tiap fold sebagai validasi | Fold uji tidak pernah dipakai untuk memilih model (tanpa kebocoran) |
| Model utama | U-Net dan DeepLabV3+, **encoder sama** ResNet-34 pralatih ImageNet | Selisih hasil berasal dari decoder, bukan encoder |
| Ablasi | Kedua model tanpa pralatih (bobot acak) | Mengukur manfaat transfer learning pada data kecil |
| Baseline klasik | Histogram warna HSV + aturan Bayes + morfologi | Menunjukkan nilai tambah deep learning vs PCD klasik |
| Masukan | 512×512, normalisasi ImageNet | |
| Augmentasi | random resized crop, flip, rotasi ±15°, jitter warna, blur | Sama untuk semua model |
| Loss / optimizer | BCE + Dice, AdamW lr 3e-4, cosine, maks 80 epoch, patience 15 | |
| Metrik | IoU banjir, IoU latar, mIoU, Dice, precision, recall, akurasi; pada **resolusi asli** | |
| Statistik | Wilcoxon signed-rank berpasangan per foto + koreksi Holm, CI bootstrap 95%, efek rank-biserial | |
| Efisiensi | Parameter, GFLOPs, waktu inferensi (MPS & CPU) | |

Semua nilai ada di `configs/config.yaml`.

## Cara menjalankan

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m floodseg check          # cek data + pembagian fold (results/folds.csv)
.venv/bin/python -m floodseg all --smoke    # uji jalur cepat → results_smoke/
.venv/bin/python -m floodseg train --models unet deeplabv3plus
.venv/bin/python -m floodseg train --models unet_scratch deeplabv3plus_scratch
.venv/bin/python -m floodseg baseline
.venv/bin/python -m floodseg report         # → results/report/RINGKASAN.md
```

Pelatihan bisa dilanjutkan: fold yang sudah punya `test_metrics.csv` dilewati.

## Struktur

```
configs/config.yaml     semua hiperparameter dan seed
floodseg/data.py        cek data, fold berstrata, Dataset + augmentasi (OpenCV)
floodseg/models.py      U-Net / DeepLabV3+ (segmentation_models_pytorch), parameter, FLOPs, waktu
floodseg/metrics.py     confusion matrix, IoU/Dice/precision/recall, loss BCE+Dice
floodseg/train.py       pelatihan per fold, early stopping, prediksi resolusi asli
floodseg/baseline.py    baseline klasik HSV-Bayes
floodseg/report.py      tabel, uji Wilcoxon + Holm, grafik, RINGKASAN.md
results/                hasil (per model/fold, preds/, report/)
runs/                   checkpoint (tidak di-commit)
```

## Rujukan

- Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: Convolutional Networks for Biomedical Image Segmentation. MICCAI.
- Chen, L.-C., Zhu, Y., Papandreou, G., Schroff, F., & Adam, H. (2018). Encoder-Decoder with Atrous Separable
  Convolution for Semantic Image Segmentation (DeepLabV3+). ECCV.
- He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep Residual Learning for Image Recognition. CVPR.
- Dataset: Karim, F. — Flood Area Segmentation, Kaggle: https://www.kaggle.com/datasets/faizalkarim/flood-area-segmentation
