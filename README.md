# DateSense AI

**Intelligent Insights for Date Fruit Classification**

DateSense AI is a research-oriented Streamlit web application for classifying seven date fruit varieties (**BERHI**, **DEGLET**, **DOKOL**, **IRAQI**, **ROTANA**, **SAFAVI**, and **SOGAY**) using an existing trained PyTorch Artificial Neural Network (`models/ann_model.pth`). It combines deterministic feature standardization, strict input validation, single-record and batch CSV inference, interactive dataset exploration, and transparent model evaluation.

**Live Streamlit App:** [https://mehedinoorneo-datesense-ai-app-0k1ovb.streamlit.app/](https://mehedinoorneo-datesense-ai-app-0k1ovb.streamlit.app/)

---

## Model & Dataset Overview

- **Dataset:** `data/DateFruit_Dataset.csv` (898 records, 34 numerical features, 7 classes, 0 missing values, 0 duplicates)
- **Split & Preprocessing:** `train_test_split(test_size=0.2, random_state=42)`, `LabelEncoder` fit on original labels, `StandardScaler` fit strictly on `X_train` (718 records)
- **Architecture:** `Input (34) -> Linear(64) -> ReLU -> Linear(64) -> ReLU -> Linear(7)` (raw logits)
- **Training Setup:** PyTorch, Adam optimizer, `CrossEntropyLoss`, 100 epochs, batch size 32
- **Verified Evaluation Results:**
  - Training accuracy: **99.44%** (718 samples)
  - Testing accuracy: **94.44%** (180 samples)
  - Macro average: Precision **0.92**, Recall **0.94**, F1-score **0.93**
  - Weighted average: Precision **0.95**, Recall **0.94**, F1-score **0.95**

> **Note:** The ANN operates on 34 extracted numerical morphological, color, and wavelet measurements. It does not directly process raw fruit images.

---

## Project Structure

```text
DateSense-AI/
├── app.py                          # Main Streamlit entrypoint & navigation router
├── pages/
│   ├── 1_Overview.py               # Overview dashboard, KPIs, variety showcase, quick actions
│   ├── 2_Single_Classification.py  # 34-feature structured form & probability breakdown
│   ├── 3_Batch_Classification.py   # CSV template, validation report, batched PyTorch inference
│   ├── 4_Dataset_Analytics.py      # Interactive EDA, scatter plots, correlation heatmap, class-wise distributions
│   ├── 5_Model_Performance.py      # Training loss curve, confusion matrix, classification report, architecture
│   ├── 6_Prediction_History.py     # Session-scoped search, filtering, sorting, CSV export
│   └── 7_About.py                  # Methodology, preprocessing integrity, limitations, tech stack
├── components/
│   ├── sidebar.py                  # Branded sidebar navigation & runtime summary
│   ├── header.py                   # Standardized page headers
│   ├── metric_cards.py             # Reusable KPI cards
│   ├── charts.py                   # Plotly research charts
│   ├── result_cards.py             # Prediction result & variety showcase cards
│   └── styles.py                   # Custom CSS design system
├── utils/
│   ├── constants.py                # Palette tokens, 34 feature schema, verified metrics & loss log
│   ├── data_loader.py              # Cached dataset loading & descriptive summaries
│   ├── model_loader.py             # ANNC PyTorch architecture & CPU/CUDA safe loading
│   ├── preprocessing.py            # Deterministic LabelEncoder & StandardScaler reconstruction
│   ├── prediction.py               # Single, batch, and test-split evaluation inference
│   ├── validation.py               # Strict numeric, missing, and infinity validation
│   └── helpers.py                  # Session history, CSV formatters, result interpretation
├── models/
│   └── ann_model.pth               # Existing trained PyTorch state_dict
├── assets/
│   ├── ann_training_loss.png       # Original training loss plot
│   ├── confusion_matrix.png        # Original confusion matrix plot
│   └── logo.png                    # DateSense AI botanical emblem
├── data/
│   └── DateFruit_Dataset.csv       # Original 898-record Date Fruit dataset
├── .streamlit/
│   └── config.toml                 # Agricultural theme & server settings
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Local Execution

1. **Create and activate a Python environment (Python 3.10–3.12 recommended):**

   ```bash
   python -m venv .venv
   # Windows PowerShell
   .venv\Scripts\Activate.ps1
   # macOS / Linux
   source .venv/bin/activate
   ```

2. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Streamlit application:**

   ```bash
   streamlit run app.py
   ```

The application runs on CPU automatically when CUDA is unavailable.

---

## Deploying to Streamlit Community Cloud

1. Push this repository to GitHub, ensuring `models/ann_model.pth`, `data/DateFruit_Dataset.csv`, `assets/`, `.streamlit/config.toml`, `requirements.txt`, and `app.py` are committed.
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) and click **New app**.
3. Select your repository, branch, and set **Main file path** to `app.py`.
4. Click **Deploy**. No API keys or secrets are required.
