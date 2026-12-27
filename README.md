**English** | [فارسی](README.fa.md)

# Laptop Price Intelligence

End-to-end machine learning project on 11,768 laptop records: exploratory analysis, price prediction (regression), price category prediction (classification) and market segmentation (clustering).

## Results

| Task | Best model | Test performance |
|---|---|---|
| Regression | SVR on log-price | MAE $95.9, RMSE $123.1, R² 0.991 |
| Classification | SVC (Budget / Mid-range / Premium) | Accuracy 0.938, macro F1 0.938 |
| Clustering | KMeans, k = 4 | Silhouette 0.265 (weak cluster structure) |

![Correlation heatmap](reports/07_correlation_heatmap.png)
![Actual vs predicted price](reports/09_actual_vs_predicted.png)
![Confusion matrix and ROC curves](reports/14_confusion_matrix_roc.png)
![Market segments](reports/18_segments_pca_profile.png)

## Dataset

- 11,768 laptops and 11 columns: brand, processor, RAM, storage, GPU, screen size, resolution, battery life, weight, operating system and price.
- Source: [Laptop Price Dataset on Kaggle](https://www.kaggle.com/datasets/armaanpreet123/laptop-price-dataset). License: see the Kaggle page.
- No missing values, duplicated rows or non-positive numbers.
- About 5% of prices are statistical outliers (IQR rule), but they belong to high-end laptops (mostly 64 GB RAM and top CPU tiers), so they were kept and handled with a log transform.
- The data appears to be **synthetic**: for example 613 Apple laptops have AMD CPUs, 963 Apple laptops do not run macOS and 2,617 non-Apple laptops run macOS. These rows were kept because they are widespread, so results describe this dataset and should not be generalized to the real laptop market.

## Methodology

1. **EDA:** price distribution, median price by brand, CPU tier, RAM, resolution, GPU and storage, and a correlation heatmap.
2. **Feature engineering:** CPU level and vendor, storage size and type, dedicated GPU flag and total pixels. Redundant columns (`Processor`, `Storage`, `Resolution`, `PPI`) are excluded from the models.
3. **Regression:** Linear Regression, Ridge, Lasso, KNN, Decision Tree, SVR and AdaBoost, compared with 5-fold cross-validation on raw and log-price. SVR and Lasso were tuned with `GridSearchCV`.
4. **Classification:** categories from training-set price terciles. KNN, Decision Tree, SVC, One-vs-Rest SVC and AdaBoost, compared with stratified cross-validation. SVC and Decision Tree were tuned.
5. **Clustering:** KMeans, Agglomerative, DBSCAN and MeanShift, compared by silhouette score.

Scaling and encoding are fitted on training data only inside scikit-learn pipelines, and models were selected with cross-validation on the training set (the test set was used only for the final evaluation), so there is no data leakage.

## Key Findings

**EDA**
- Price is right-skewed (skewness 1.76, reduced to 0.14 after log transform).
- RAM is the strongest driver: median price rises from $1,285 (4 GB) to $3,283 (64 GB). Resolution has a similar effect, from $1,332 (1366x768) to $2,584 (3840x2160).
- Higher CPU tiers cost more, and Intel and AMD are similar within each tier.
- Apple, Razer and MSI are noticeably more expensive than other brands.
- Integrated GPUs and HDD storage are cheaper; differences among dedicated GPUs and SSD sizes are small.
- Correlation with price: RAM 0.62, CPU level 0.43, total pixels 0.42, dedicated GPU 0.21. Screen size, battery life, weight and storage size are close to zero.

**Regression**
- Modeling log-price roughly halves the error of linear models (MAE from about $327 to $165). SVR with raw price fails because its default settings do not suit a target on the scale of thousands.
- Tuned SVR reaches test MAE $95.9 (R² 0.991); tuned Lasso reaches MAE $166.5 (R² 0.972); the median-price baseline has MAE $948.5.
- Error is about $85-89 below $3,000, $121 for $3,000-5,000 and $176 above $5,000. Apple has the highest MAE ($118) and Acer the lowest ($85).
- Permutation importance: RAM, total pixels, CPU level and brand matter most. Battery life, weight, operating system and CPU vendor have almost no effect.

**Classification**
- Categories: Budget (under $1,442), Mid-range ($1,442 to $2,343) and Premium (above $2,343). Classes are balanced.
- SVC is the best model (test accuracy 0.938); tuned Decision Tree reaches 0.888. One-vs-Rest SVC is worse than the default SVC (0.891 vs 0.925 in cross-validation) because Mid-range sits between the other two classes.
- Premium is the easiest class (F1 0.968), Mid-range the hardest (F1 0.904, AUC 0.937).
- 145 of 2,354 laptops are misclassified and none confuses Budget with Premium. About 31% of laptops within $100 of a threshold are misclassified, versus under 1% beyond $250.

**Clustering**
- Price is not used for clustering, only to describe segments afterwards.
- The data has only 792 unique feature combinations. There is no clear elbow, silhouette stays between 0.24 and 0.29 for every k, and no method finds well-separated clusters.
- DBSCAN finds 17 small groups with 3% noise, and its higher silhouette (0.361) is misleading because noise points are excluded. MeanShift finds only 2 clusters.
- KMeans with k = 4 was chosen for interpretability:

| Segment | Laptops | Median price | Main characteristic |
|---|---|---|---|
| 1 | 1,653 | $1,273 | No dedicated GPU |
| 2 | 1,981 | $1,698 | HDD storage |
| 3 | 6,517 | $1,757 | Mainstream: SSD, dedicated GPU, 4 to 32 GB RAM |
| 4 | 1,617 | $3,590 | 64 GB RAM |

Each segment is defined by a single attribute, so these are descriptive segments rather than natural market groups.

## Limitations

- The near-perfect R² suggests price follows a simple rule from these features, which fits synthetic data. Real market data would be noisier.
- Features are discrete, so distance-based methods (KNN, clustering) have limited resolution.
- Saved `.pkl` files depend on the library versions in `requirements.txt`.

## Future Work

- Validate on real laptop listings, ideally with a time dimension.
- Try tree ensembles (Random Forest, Gradient Boosting) and a wider hyperparameter search.
- Add CPU and GPU generation features.
- Deploy the models behind a small web app.

## Project Structure

```text
├── data/        raw and processed datasets
├── models/      saved pipelines (.pkl)
├── reports/     figures
├── main.ipynb   full analysis
├── requirements.txt
└── LICENSE
```

## How to Run

Developed and tested with Python 3.15 and scikit-learn 1.9.1.

```bash
git clone https://github.com/matinesmaeilzadeh/laptop-price-prediction-ml.git
cd laptop-price-prediction-ml
python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook main.ipynb
```

Run all cells in order. The hyperparameter search takes a few minutes.

## Using the Saved Models

```python
import pickle
import pandas as pd

with open("models/regression_pipeline.pkl", "rb") as file:
    model = pickle.load(file)

laptop = pd.DataFrame([{
    "RAM (GB)": 32, "CPU Level": 3, "Storage (GB)": 1024, "Total Pixels": 1920 * 1080,
    "Screen Size (inch)": 15.6, "Battery Life (hours)": 10, "Weight (kg)": 1.8,
    "Is SSD": 1, "Dedicated GPU": 1,
    "Brand": "Dell", "CPU Vendor": "Intel", "GPU": "Nvidia RTX 3060", "Operating System": "Windows",
}])
print(model.predict(laptop))
```

The classification model takes the same input and returns the category. The clustering file is a dictionary with the keys `pipeline`, `segment_map` and `features`.

**Note:** `pickle` files can run arbitrary code when loaded. Only load models from sources you trust.

## References

- Harahap, R., Karpen, Yenni, H., & Jamaris, M. (2025). Implementasi Algoritma Regresi Linear Untuk Memprediksi Harga Laptop. *Jurnal Ilmiah BETRIK*, 16(2), 157-171. [Article page](https://ejournal.pppmitpa.or.id/index.php/betrik/article/view/206) | [PDF](https://ejournal.pppmitpa.or.id/index.php/betrik/article/download/206/159)

## Author

Mohammad Matin Esmaeilzadeh - [GitHub](https://github.com/matinesmaeilzadeh)

## License

Code is released under the MIT License. The dataset has its own license, see the source above.
