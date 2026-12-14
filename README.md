# Skin Lesion Classification on HAM10000

Classification of 7 skin lesion types from dermoscopic images using a pretrained **EfficientNetV2-S** fused with patient metadata (age, sex, body site), built with TensorFlow/Keras.

> **Research and education only. This is not a diagnostic tool.**

## Why this project

My first version (VGG16) used a random per-image split. HAM10000 contains several images of the same lesion, so the same lesion appeared in both train and test and the results were over-optimistic. This version fixes the evaluation protocol and the modelling.

## Pipeline

1. **Lesion-grouped split** (`StratifiedGroupKFold` on `lesion_id`) into train / validation / test, with an automatic check that no lesion appears in two sets.
2. **Model:** EfficientNetV2-S (ImageNet weights) on 240x320 images, concatenated with a small dense branch for metadata.
3. **Two-stage fine-tuning:** head only with a frozen backbone, then the last 150 backbone layers (BatchNorm kept frozen) at a lower learning rate.
4. **Class imbalance (67% nevus):** softened class weights, label smoothing, early stopping on validation macro-F1.
5. **Decision scales per class**, tuned on the validation set only, never on the test set.
6. **Evaluation:** balanced accuracy, macro-F1, confusion matrix, per-class ROC-AUC, test-time augmentation, Grad-CAM.

## Results (lesion-disjoint test set, 2,014 images)

| Model | Accuracy | Balanced acc. | Macro-F1 | Melanoma recall |
|---|---|---|---|---|
| Previous VGG16 notebook (leaky split)* | 0.596 | 0.480 | 0.370 | 0.650 |
| EfficientNetV2-S + metadata, raw argmax | 0.798 | 0.628 | 0.633 | 0.523 |
| EfficientNetV2-S + metadata, tuned scales | 0.805 | 0.654 | 0.643 | 0.572 |

\*Evaluated on a different, leaky split, so it is shown for context and is not a controlled comparison.

Accuracy alone is misleading here because most images are nevus, so **macro-F1 and balanced accuracy** are the main metrics. The weakest classes are `df` (F1 0.47) and `mel` (F1 0.55).

![Confusion matrix](results/confusion_matrix.png)

## Limitations

- Single train/validation/test split, no cross-validation and no external test set (for example ISIC 2019/2020).
- HAM10000 comes from a limited number of sources and has little skin-tone diversity.
- Melanoma recall (0.57) is too low for any clinical use.
- Per-class scales are tuned on validation data, so the gap between raw and tuned results shows how sensitive the decision thresholds are.

## Run it

1. Open `skin_lesion_classification.ipynb` in Google Colab (GPU runtime): [Open in Colab](YOUR_COLAB_LINK).
2. Add your Kaggle token in Colab **Secrets** as `KAGGLE_API_TOKEN` and enable notebook access. Never paste a token into the notebook.
3. Run all cells. The dataset is downloaded automatically from Kaggle.

To run locally: `pip install -r requirements.txt`.

## Data

[HAM10000](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000) (Tschandl et al., 2018), for non-commercial use (the Kaggle page lists CC-BY-NC-SA-4.0). The dataset is not included in this repository.

## Possible next steps

- Ablations: metadata branch, color constancy, training from scratch vs. pretrained.
- Larger backbones (EfficientNetV2-M, ConvNeXt) and seed ensembling.
- External validation on ISIC.

## Author

Fatima Zahra Mounach, [LinkedIn](YOUR_LINKEDIN_LINK)
