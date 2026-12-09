# Data

Raw images are **not** committed. `data/raw/` is gitignored.

| Field | Value |
| --- | --- |
| Source | Kaggle [kmader/skin-cancer-mnist-ham10000](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000) |
| Original | [HAM10000 on Harvard Dataverse](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T), paper: [Tschandl et al. 2018](https://arxiv.org/abs/1803.10417) |
| Version | Kaggle upload of 2018-09-20 |
| License | CC BY-NC-SA 4.0 |
| Size | 5.6 GB download (each image folder appears twice) |
| Images | 10,015 dermatoscopic images, 600x450 RGB |
| Classes | 7: akiec, bcc, bkl, df, mel, nv, vasc |

## Files we use

- `raw/HAM10000_metadata.csv`: one row per image (`lesion_id`, `image_id`, `dx`, age, sex, body site).
- `raw/HAM10000_images_part_1/`, `raw/HAM10000_images_part_2/`: the images.
- `split.csv` (committed): our fixed 70/15/15 split, made once by `src/scripts/make_split.py`.

## Download

```
uvx kaggle datasets download kmader/skin-cancer-mnist-ham10000 -p data/raw --unzip
```
