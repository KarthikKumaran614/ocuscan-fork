# Photo-based heart model: China-Fundus-CIMT validation

**Result: the photos did not add to age and sex, so no photo-based heart model is used in the app.**

## Data

China-Fundus-CIMT (Guo et al., *Scientific Data* 2025; figshare 10.6084/m9.figshare.27907056, CC0). It has fundus photos of both eyes and carotid intima-media thickness (CIMT) measured by ultrasound. A CIMT of 0.9 mm or more marks a thickened carotid wall, an early sign of atherosclerosis. The archive download was cut short, so 2,035 of its 2,903 patients were used (4,071 photos). This subset matches the full dataset: 72.8% vs 70.8% thickened, mean age 48.5 vs 47.9, the same sex mix, and all 100 patients of the official test split.

## Method

`python -m tools.train_systemic --cimt DATA --repeats 3 --permutations 99`

- Photo features: the frozen OcuScan encoder, averaged over both eyes and reduced by PCA inside each training fold.
- Compared models: logistic regression on age and sex, against the same with the photo features added.
- Validation: 5-fold patient-level cross-validation repeated 3 times, a paired bootstrap of the AUC gain, and a permutation test that shuffles the photo features between patients.

## Results

| | AUC, age and sex | AUC, age, sex and photos | Gain (95% CI) |
| :--- | :--- | :--- | :--- |
| Cross-validation (2,036 patients, 1482 thickened) | 0.849 (0.831-0.868) | 0.845 (0.827-0.864) | -0.003 (-0.008 to +0.001) |
| Official test split (100 patients) | 0.947 | 0.945 | -0.002 (-0.022 to +0.015) |

Permutation test p = 0.06, so no added value was shown.

Further checks on the same data (5-fold cross-validation):

- Age alone: AUC 0.841.
- Photos alone: AUC 0.765 with 32 PCA components, 0.773 with 128.
- Age, sex and photos with 128 components: AUC 0.825.
- Gradient boosting, age and sex: AUC 0.836. Adding the photos: 0.826.
- The photo features estimate age with a correlation of 0.80 and a mean error of 5.9 years.

## Interpretation

The photos carry systemic information, but on this dataset it is almost all information that age already provides. A network fine-tuned end to end might do slightly better; that was not run on a CPU. The app therefore keeps the WHO 2019 cardiovascular risk model as its heart result. The trained model failed its added-value test, so the app's gate would refuse it, and it is not shipped.
