# Olive Oil Price Predictor

End-to-end MVP που προβλέπει την εβδομαδιαία τιμή παραγωγού ελαιολάδου στην
Ευρωπαϊκή Ένωση, δοθέντων χώρας, κατηγορίας προϊόντος, εβδομάδας-στόχου και
πρόσφατου ιστορικού τιμών. Δημιουργήθηκε για το **AIN5301EN — Εισαγωγή στην
Τεχνητή Νοημοσύνη (2025-2026), Εργασία 2 — Portfolio**.

- **Φοιτητής:** Μάκης Τσιντίλας
- **Stack:** Python · scikit-learn · Flask · Docker
- **Dataset:** [European Commission, DG AGRI — Olive oil market prices](https://agriculture.ec.europa.eu/data-and-analysis/markets/price-data/price-monitoring-sector/olive-oil_en) (60.443 εβδομαδιαίες γραμμές, 2010-2026)
- **Καλύτερο μοντέλο:** Linear Regression — **R² = 0,97**, **MAPE = 4,68 %** σε χρονολογικό hold-out (δεδομένα από 01/01/2024 και μετά)

---

## Δομή αποθετηρίου

```
olive-oil-price-predictor/
├── app/                     # Flask web εφαρμογή
│   ├── app.py
│   ├── templates/index.html
│   └── static/style.css
├── data/
│   ├── raw/                 # αρχικό .xlsx από την Ευρωπαϊκή Επιτροπή
│   └── processed/           # παράγεται από το preprocess.py
├── docs/                    # σχήματα EDA και screenshots της εφαρμογής
├── models/                  # model.pkl + metadata.json
├── notebooks/               # 01_eda_and_preprocessing.ipynb
├── src/
│   ├── preprocess.py
│   ├── train.py
│   ├── make_eda_plots.py
│   └── make_sample_predictions.py
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

---

## Γρήγορη εκκίνηση (Docker — συνιστώμενο)

```bash
docker compose up --build
```

Άνοιξε <http://localhost:5000>.

## Γρήγορη εκκίνηση (τοπική Python)

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt

python src/preprocess.py        # παράγει data/processed/olive_oil_features.csv
python src/train.py             # παράγει models/model.pkl + metadata.json
python -m flask --app app.app run --host 127.0.0.1 --port 5000
```

## Αναπαραγωγή σχημάτων και πίνακα δειγμάτων

```bash
python src/make_eda_plots.py            # docs/figures/*.png
python src/make_sample_predictions.py   # docs/sample_predictions.csv
```

---

## Endpoints

```
GET  /          → HTML φόρμα
POST /predict   → HTML φόρμα με την προβλεπόμενη τιμή
GET  /health    → {"status": "ok", "model": "LinearRegression"}
```

---

## Model card (σύνοψη)

| Ιδιότητα | Τιμή |
|---|---|
| Αλγόριθμος | Linear Regression |
| Preprocessing | OneHotEncoder (χώρα, προϊόν) + StandardScaler (αριθμητικά + lags) |
| Train rows | 51.992 (πριν 01/01/2024) |
| Test rows | 8.451 (από 01/01/2024) |
| RMSE (test) | 49,55 €/100 kg |
| MAE (test) | 26,18 €/100 kg |
| R² (test) | 0,9703 |
| MAPE (test) | 4,68 % |

Πλήρης αξιολόγηση, συμπεριλαμβανομένης της σύγκρισης με Random Forest και
Gradient Boosting, βρίσκεται στο portfolio document της εργασίας.
