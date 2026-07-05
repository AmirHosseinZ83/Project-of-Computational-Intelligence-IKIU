# پیش‌بینی ریزش مشتری با Pipeline استاندارد MLOps

پیاده‌سازی یک Pipeline کامل و قابل‌تکرار برای پیش‌بینی ریزش مشتریان (Customer Churn) با استفاده از دیتاست
Telco Customer Churn (IBM Dataset). پروژه شامل نسخه‌بندی داده، آموزش و مقایسه چند مدل یادگیری ماشین، ثبت
کامل تجربیات در MLflow، و استقرار بهترین مدل به‌صورت یک سرویس Docker است.

## ساختار پروژه

```
project/
├── data/
│   ├── v1/        # داده خام (اکسل اصلی)
│   ├── v2/        # داده پاکسازی‌شده
│   └── v3/        # داده مهندسی‌شده (feature engineering)
├── src/
│   ├── data_loader.py     # بارگذاری داده خام
│   ├── preprocessing.py   # پاکسازی، حذف نشت داده، انکود کردن
│   ├── features.py        # ساخت ویژگی جدید + استانداردسازی
│   ├── train.py            # تعریف مدل‌ها + Cross Validation + آموزش
│   ├── evaluate.py         # محاسبه متریک‌ها روی Validation/Test
│   ├── mlflow_utils.py     # اتصال به MLflow، ثبت پارامتر/متریک/آرتیفکت
│   └── models.py            # orchestrator: split داده + اجرای train/evaluate/log برای هر مدل
├── run_pipeline.py          # نقطه ورود اصلی: کل زنجیره را با یک اجرا انجام می‌دهد
├── select_best_model.py      # پیدا کردن و ثبت بهترین مدل در Model Registry (برای Docker)
├── test_inference.py         # تست سرویس مستقرشده با یک درخواست نمونه
├── requirements.txt
└── README.md
```

## نصب

```bash
python3 -m venv venv
source venv/bin/activate        # ویندوز: venv\Scripts\activate
pip install -r requirements.txt
```

پیش‌نیازها: Python 3.11+، Docker (برای مرحله استقرار).

## دیتاست و نسخه‌بندی داده

از دیتاست [Telco Customer Churn (IBM)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
استفاده شده که حدود ۷۰۴۳ مشتری یک شرکت مخابراتی را شامل می‌شود. هدف پیش‌بینی ستون `ChurnValue` است
(۱ = مشتری رفته، ۰ = مشتری مانده).

داده در سه نسخه مجزا نگه‌داری می‌شود تا اثر هر مرحله روی عملکرد مدل شفاف باشد:

| نسخه | توضیح |
|------|-------|
| v1 | داده خام، بدون تغییر (فایل اکسل اصلی) |
| v2 | پاکسازی‌شده: حذف ستون‌های شناسایی و ستون‌های نشت‌دهنده (`ChurnReason` و مشابه)، تبدیل `TotalCharges` به عدد، One-Hot Encoding متغیرهای دسته‌ای |
| v3 | مهندسی‌شده: افزودن ویژگی ترکیبی `ChargesRatio`، استانداردسازی (`StandardScaler`) ویژگی‌های عددی پیوسته |

## اجرای کامل Pipeline

ساده‌ترین راه اجرای کل پروژه (از داده خام تا لاگ در MLflow) با یک دستور:

```bash
python run_pipeline.py
```

این دستور به‌ترتیب:
1. داده خام (v1) را بار می‌کند
2. پاکسازی می‌کند و در `data/v2/` ذخیره می‌کند
3. مهندسی ویژگی انجام می‌دهد و در `data/v3/` ذخیره می‌کند
4. ۴ مدل را روی v2 و v3 آموزش، ارزیابی، و در MLflow ثبت می‌کند

اگر داده‌های v2/v3 از قبل موجود باشند و فقط بخواهید مدل‌سازی را دوباره اجرا کنید:

```bash
python src/models.py
```

## آموزش و ارزیابی مدل‌ها

برای هر نسخه داده (v2 و v3)، چهار مدل زیر آموزش داده می‌شوند:

- Logistic Regression
- Random Forest
- XGBoost
- CatBoost

**روش ارزیابی:**
- داده به `Train` (۷۰٪)، `Validation` (۱۵٪) و `Test` (۱۵٪) تقسیم می‌شود (`stratify` بر اساس برچسب).
- روی داده Train، 5-Fold Cross Validation اجرا می‌شود تا ثبات مدل سنجیده شود.
- داده Validation فقط برای انتخاب مدل/تنظیم استفاده می‌شود.
- ارزیابی نهایی (Accuracy, Precision, Recall, F1, ROC-AUC) فقط **یک‌بار** روی داده Test انجام می‌شود.
- `seed=42` در تمام مراحل ثابت است تا نتایج قابل بازتولید باشند.

### نتایج نهایی روی داده Test

**نسخه v2:**

| مدل | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|-----|----------|-----------|--------|----------|---------|
| Logistic Regression | 0.9215 | 0.8530 | 0.8500 | 0.8515 | 0.9770 |
| Random Forest | 0.9357 | 0.8813 | 0.8750 | 0.8781 | 0.9769 |
| XGBoost | 0.9300 | 0.8552 | 0.8857 | 0.8702 | 0.9841 |
| CatBoost | 0.9338 | 0.8723 | 0.8786 | 0.8754 | 0.9838 |

**نسخه v3:**

| مدل | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|-----|----------|-----------|--------|----------|---------|
| Logistic Regression | 0.9205 | 0.8500 | 0.8500 | 0.8500 | 0.9769 |
| Random Forest | **0.9395** | 0.8971 | 0.8714 | 0.8841 | 0.9769 |
| XGBoost | 0.9319 | 0.8714 | 0.8714 | 0.8714 | 0.9839 |
| CatBoost | 0.9338 | 0.8697 | 0.8821 | 0.8759 | **0.9845** |

نکات کلیدی:
- Logistic Regression روی v2 (بدون اسکیل کردن) با `ConvergenceWarning` مواجه می‌شود؛ روی v3 (بعد از استانداردسازی) بدون مشکل و در کمتر از ۱ ثانیه همگرا می‌شود.
- Random Forest روی v3 بالاترین Accuracy کلی را دارد.
- CatBoost روی v3 بالاترین ROC-AUC را دارد و برای شناسایی مشتریان در شرف ریزش انتخاب نهایی است.

## ردیابی تجربیات با MLflow

تمام Runها (پارامترها، متریک‌ها، Confusion Matrix، و خود مدل آموزش‌دیده) در MLflow با Backend سبک SQLite ثبت می‌شوند.

برای مشاهده رابط گرافیکی:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

سپس مرورگر را روی `http://127.0.0.1:5000` باز کنید. زیر Experiment با نام `Telco_Customer_Churn`، ۸ Run
(۴ مدل × ۲ نسخه داده) قابل مشاهده و مقایسه هستند.

## استقرار بهترین مدل با Docker

مرحله ۱ — پیدا کردن بهترین مدل (بر اساس ROC-AUC، روی آخرین نسخه داده یعنی v3) و ثبت آن در MLflow Model Registry:

```bash
python select_best_model.py
```

این اسکریپت شماره نسخه ثبت‌شده و دستور ساخت Docker Image را چاپ می‌کند.

مرحله ۲ — ساخت Docker Image با استفاده از قابلیت داخلی MLflow:

```bash
mlflow models build-docker -m "models:/ChurnPredictionModel/<VERSION>" -n churn-predictor --env-manager local
```

مرحله ۳ — اجرای سرویس:

```bash
docker run -p 5001:8080 churn-predictor
```

مرحله ۴ — تست سرویس با یک درخواست نمونه:

```bash
python test_inference.py
```

نمونه خروجی موفق:
```
Status code: 200
Predictions: {'predictions': [1, 1, 1]}
```

## نکات محیطی

- روی MLflow نسخه ۳.x، Backend فایل‌محور (`file:./mlruns`) دیگر پشتیبانی نمی‌شود؛ به همین دلیل از
  `sqlite:///mlflow.db` استفاده شده است.
- اگر پروژه بین دو سیستم‌عامل مختلف (مثلاً ویندوز و لینوکس) منتقل شود، مسیرهای مطلق ذخیره‌شده در
  `mlflow.db` (ستون‌های `artifact_location` در جدول‌های `experiments`/`logged_models` و `storage_location`
  در `model_versions`) باید به مسیر جدید به‌روزرسانی شوند.
- در محیط‌هایی با محدودیت دسترسی به Docker Hub / PyPI، استفاده از VPN یا Registry Mirror ممکن است لازم شود.
