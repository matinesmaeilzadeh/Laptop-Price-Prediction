[English](README.md) | **فارسی**

<div dir="rtl">

# هوش قیمت لپ‌تاپ (Laptop Price Intelligence)

پروژه یادگیری ماشین از ابتدا تا انتها روی ۱۱,۷۶۸ لپ‌تاپ: تحلیل اکتشافی داده، پیش‌بینی قیمت (Regression)، پیش‌بینی دسته قیمت (Classification) و بخش‌بندی بازار (Clustering).

## نتایج

| وظیفه | بهترین مدل | عملکرد روی داده test |
|---|---|---|
| Regression | SVR روی لگاریتم قیمت | MAE برابر 95.9 دلار، RMSE برابر 123.1 دلار، R² برابر 0.991 |
| Classification | SVC (ارزان / میان‌رده / گران) | Accuracy برابر 0.938، macro F1 برابر 0.938 |
| Clustering | KMeans با k = 4 | Silhouette برابر 0.265 (ساختار خوشه‌ای ضعیف) |

</div>

![Correlation heatmap](reports/07_correlation_heatmap.png)
![Actual vs predicted price](reports/09_actual_vs_predicted.png)
![Confusion matrix and ROC curves](reports/14_confusion_matrix_roc.png)
![Market segments](reports/18_segments_pca_profile.png)

<div dir="rtl">

## دیتاست

- ۱۱,۷۶۸ لپ‌تاپ و ۱۱ ستون: برند، پردازنده، RAM، حافظه ذخیره‌سازی، GPU، اندازه صفحه، رزولوشن، عمر باتری، وزن، سیستم‌عامل و قیمت.
- منبع: [Laptop Price Dataset در Kaggle](https://www.kaggle.com/datasets/armaanpreet123/laptop-price-dataset). مجوز (License): صفحه Kaggle را ببینید.
- داده مقدار گمشده، ردیف تکراری یا عدد صفر و منفی ندارد.
- حدود ۵٪ قیمت‌ها طبق قاعده IQR پرت آماری هستند، ولی متعلق به لپ‌تاپ‌های رده بالا (بیشتر با RAM برابر 64 گیگابایت و پردازنده‌های رده Top) هستند؛ بنابراین حذف نشدند و با تبدیل لگاریتمی مدیریت شدند.
- داده به نظر **مصنوعی (synthetic)** می‌رسد: برای مثال 613 لپ‌تاپ Apple پردازنده AMD دارند، 963 لپ‌تاپ Apple با macOS کار نمی‌کنند و 2,617 لپ‌تاپ غیر Apple دارای macOS هستند. این ردیف‌ها چون فراوان‌اند نگه داشته شدند؛ پس نتایج فقط درباره همین دیتاست است و نباید به بازار واقعی لپ‌تاپ تعمیم داده شود.

## روش‌شناسی

1. **EDA:** توزیع قیمت، میانه قیمت بر اساس برند، رده CPU، RAM، رزولوشن، GPU و حافظه ذخیره‌سازی، و heatmap همبستگی.
2. **مهندسی ویژگی:** سطح و سازنده CPU، اندازه و نوع حافظه ذخیره‌سازی، نشانگر GPU مجزا و تعداد کل پیکسل‌ها. ستون‌های تکراری (`Processor`، `Storage`، `Resolution` و `PPI`) از مدل‌ها کنار گذاشته شدند.
3. **Regression:** مدل‌های Linear Regression، Ridge، Lasso، KNN، Decision Tree، SVR و AdaBoost با cross-validation پنج‌بخشی روی قیمت خام و لگاریتم قیمت مقایسه شدند. مدل‌های SVR و Lasso با `GridSearchCV` تنظیم شدند.
4. **Classification:** دسته‌ها از صدک‌های ۳۳ و ۶۷ قیمت داده train ساخته شدند. مدل‌های KNN، Decision Tree، SVC، One-vs-Rest SVC و AdaBoost با cross-validation طبقه‌بندی‌شده (stratified) مقایسه شدند. مدل‌های SVC و Decision Tree تنظیم شدند.
5. **Clustering:** مدل‌های KMeans، Agglomerative، DBSCAN و MeanShift با معیار silhouette مقایسه شدند.

مقیاس‌دهی (scaling) و رمزگذاری (encoding) فقط روی داده train و داخل pipelineهای scikit-learn انجام می‌شود. انتخاب مدل‌ها با cross-validation روی داده train بوده و داده test فقط برای ارزیابی نهایی استفاده شده است؛ بنابراین نشت داده (data leakage) وجود ندارد.

## یافته‌های کلیدی

**EDA**

- قیمت چوله به راست است (چولگی 1.76 که بعد از تبدیل لگاریتمی به 0.14 می‌رسد).
- RAM قوی‌ترین عامل قیمت است: میانه قیمت از 1,285 دلار (4 گیگابایت) تا 3,283 دلار (64 گیگابایت) بالا می‌رود. رزولوشن اثر مشابهی دارد: از 1,332 دلار (1366x768) تا 2,584 دلار (3840x2160).
- رده‌های بالاتر CPU گران‌ترند و Intel و AMD در هر رده قیمت مشابهی دارند.
- برندهای Apple، Razer و MSI به‌وضوح گران‌تر از بقیه هستند.
- لپ‌تاپ‌های دارای GPU مجتمع (Integrated) یا حافظه HDD ارزان‌ترند؛ تفاوت بین GPUهای مجزا و ظرفیت‌های مختلف SSD کم است.
- همبستگی با قیمت: RAM برابر 0.62، سطح CPU برابر 0.43، تعداد کل پیکسل‌ها برابر 0.42 و GPU مجزا برابر 0.21. اندازه صفحه، عمر باتری، وزن و ظرفیت ذخیره‌سازی تقریباً صفر هستند.

**Regression**

- مدل‌سازی لگاریتم قیمت، خطای مدل‌های خطی را تقریباً نصف می‌کند (MAE از حدود 327 به 165 دلار). SVR روی قیمت خام شکست می‌خورد، چون تنظیمات پیش‌فرضش برای هدفی در مقیاس هزارها مناسب نیست.
- SVR تنظیم‌شده به MAE برابر 95.9 دلار (R² برابر 0.991) روی test می‌رسد؛ Lasso تنظیم‌شده به MAE برابر 166.5 دلار (R² برابر 0.972) و مدل پایه (پیش‌بینی میانه قیمت) MAE برابر 948.5 دلار دارد.
- خطا برای لپ‌تاپ‌های زیر 3,000 دلار حدود 85 تا 89 دلار، برای 3,000 تا 5,000 دلار برابر 121 دلار و بالای 5,000 دلار برابر 176 دلار است. Apple بیشترین MAE (118 دلار) و Acer کمترین (85 دلار) را دارد.
- اهمیت ویژگی‌ها (Permutation importance): RAM، تعداد کل پیکسل‌ها، سطح CPU و برند مهم‌ترین هستند. عمر باتری، وزن، سیستم‌عامل و سازنده CPU تقریباً بی‌اثرند.

**Classification**

- دسته‌ها: ارزان (زیر 1,442 دلار)، میان‌رده (1,442 تا 2,343 دلار) و گران (بالای 2,343 دلار). کلاس‌ها متوازن هستند.
- SVC بهترین مدل است (دقت test برابر 0.938) و Decision Tree تنظیم‌شده به 0.888 می‌رسد. One-vs-Rest SVC از SVC پیش‌فرض ضعیف‌تر است (0.891 در برابر 0.925 در cross-validation)، چون قیمت میان‌رده بین دو کلاس دیگر قرار دارد.
- دسته «گران» ساده‌ترین کلاس است (F1 برابر 0.968) و «میان‌رده» سخت‌ترین (F1 برابر 0.904 و AUC برابر 0.937).
- 145 لپ‌تاپ از 2,354 لپ‌تاپ اشتباه دسته‌بندی شده‌اند و هیچ‌کدام «ارزان» را با «گران» اشتباه نگرفته‌اند. حدود 31٪ لپ‌تاپ‌هایی که فاصله قیمتشان تا مرز دسته‌ها کمتر از 100 دلار است اشتباه طبقه‌بندی شده‌اند، در حالی که این مقدار برای فاصله بیش از 250 دلار کمتر از 1٪ است.

**Clustering**

- قیمت در خوشه‌بندی استفاده نشده و فقط برای توصیف segmentها به کار رفته است.
- داده فقط 792 ترکیب یکتا از ویژگی‌ها دارد. نقطه «آرنج» (elbow) روشنی وجود ندارد، silhouette برای هر k بین 0.24 و 0.29 می‌ماند و هیچ روشی خوشه‌های کاملاً جدا پیدا نمی‌کند.
- DBSCAN ‏17 گروه کوچک با 3٪ نویز پیدا می‌کند و silhouette بالاترش (0.361) گمراه‌کننده است، چون نقاط نویز را حساب نمی‌کند. MeanShift فقط 2 خوشه پیدا می‌کند.
- KMeans با k = 4 به‌خاطر قابل‌تفسیر بودن انتخاب شد:

| Segment | تعداد لپ‌تاپ | میانه قیمت | ویژگی اصلی |
|---|---|---|---|
| 1 | 1,653 | 1,273 دلار | بدون GPU مجزا |
| 2 | 1,981 | 1,698 دلار | حافظه HDD |
| 3 | 6,517 | 1,757 دلار | عمومی: SSD، GPU مجزا، RAM بین 4 تا 32 گیگابایت |
| 4 | 1,617 | 3,590 دلار | RAM برابر 64 گیگابایت |

هر segment با یک ویژگی تعریف می‌شود؛ بنابراین این‌ها segmentهای توصیفی هستند، نه گروه‌های طبیعی بازار.

## محدودیت‌ها

- R² تقریباً کامل نشان می‌دهد قیمت از یک قاعده ساده بر اساس این ویژگی‌ها ساخته شده است، که با داده مصنوعی سازگار است. داده واقعی بازار پرنوسان‌تر خواهد بود.
- ویژگی‌ها گسسته‌اند، پس روش‌های مبتنی بر فاصله (KNN و Clustering) قدرت تفکیک محدودی دارند.
- فایل‌های `.pkl` ذخیره‌شده به نسخه کتابخانه‌های `requirements.txt` وابسته‌اند.

## کارهای آینده

- اعتبارسنجی روی آگهی‌های واقعی لپ‌تاپ، ترجیحاً با بُعد زمان.
- امتحان مدل‌های درختی ترکیبی (Random Forest و Gradient Boosting) و جستجوی گسترده‌تر هایپرپارامترها.
- افزودن ویژگی‌های نسل CPU و GPU.
- ارائه مدل‌ها در قالب یک برنامه وب کوچک.

## ساختار پروژه

</div>

```text
├── data/        raw and processed datasets
├── models/      saved pipelines (.pkl)
├── reports/     figures
├── main.ipynb   full analysis
├── requirements.txt
└── LICENSE
```

<div dir="rtl">

## نحوه اجرا

توسعه و تست‌شده با Python نسخه 3.15 و scikit-learn نسخه 1.9.1.

</div>

```bash
git clone https://github.com/matinesmaeilzadeh/laptop-price-prediction-ml.git
cd laptop-price-prediction-ml
python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook main.ipynb
```

<div dir="rtl">

سلول‌ها را به ترتیب اجرا کنید. جستجوی هایپرپارامترها چند دقیقه طول می‌کشد.

## استفاده از مدل‌های ذخیره‌شده

</div>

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

<div dir="rtl">

مدل Classification ورودی یکسانی می‌گیرد و دسته قیمت را برمی‌گرداند. فایل Clustering یک دیکشنری با کلیدهای `pipeline`، `segment_map` و `features` است.

**نکته:** فایل‌های `pickle` هنگام بارگذاری می‌توانند کد دلخواه اجرا کنند. فقط مدل‌های منابع قابل اعتماد را بارگذاری کنید.

## منابع

- Harahap, R., Karpen, Yenni, H., & Jamaris, M. (2025). Implementasi Algoritma Regresi Linear Untuk Memprediksi Harga Laptop. *Jurnal Ilmiah BETRIK*, 16(2), 157-171. [صفحه مقاله](https://ejournal.pppmitpa.or.id/index.php/betrik/article/view/206) | [PDF](https://ejournal.pppmitpa.or.id/index.php/betrik/article/download/206/159)

## نویسنده

Mohammad Matin Esmaeilzadeh - [GitHub](https://github.com/matinesmaeilzadeh)

## مجوز

کد تحت مجوز MIT منتشر شده است. دیتاست مجوز جداگانه خودش را دارد؛ منبع بالا را ببینید.

</div>
