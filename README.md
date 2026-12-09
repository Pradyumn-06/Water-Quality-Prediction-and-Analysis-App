# 💧 Water Quality Prediction and Analysis

A machine learning web app that predicts whether water is **safe to drink (potable)** from nine water-quality measurements. It is built with Python, scikit-learn and Flask, and runs locally in the browser.

## Features

- Web form for entering water test values
- Instant prediction: potable or not potable, with a probability score
- Trains and compares three models (Random Forest, Extra Trees, Gradient Boosting) with hyperparameter search, and keeps the best one
- Handles missing values automatically (median imputation)
- Exploratory data analysis scripts and plots (class balance, distributions, correlation heatmap)
- Red and gold themed user interface

## Tech Stack

- Python 3
- Flask
- scikit-learn
- pandas, NumPy
- matplotlib, seaborn (for EDA plots)
- joblib

## Dataset

`water_potability.csv` contains 3,276 water samples with these features:

| Feature | Description |
|---|---|
| ph | pH of the water |
| Hardness | Capacity of water to precipitate soap (mg/L) |
| Solids | Total dissolved solids (ppm) |
| Chloramines | Amount of chloramines (ppm) |
| Sulfate | Amount of sulfates dissolved (mg/L) |
| Conductivity | Electrical conductivity (μS/cm) |
| Organic_carbon | Total organic carbon (ppm) |
| Trihalomethanes | Amount of trihalomethanes (μg/L) |
| Turbidity | Measure of light-emitting property (NTU) |
| Potability | Target: 1 = potable, 0 = not potable |

## Project Structure

```
PythonProject2/
├── app.py                 # Flask web app (trains/loads the model and serves the UI)
├── server.py              # Additional server script
├── preprocess.py          # Data preprocessing
├── train_models.py        # Model training
├── evaluate_models.py     # Model evaluation
├── explore_data.py        # Exploratory data analysis
├── inspect_data.py        # Dataset inspection
├── water_potability.csv   # Dataset
├── templates/
│   ├── base.html
│   └── index.html         # Prediction form and results page
├── eda_balance.png        # Class balance plot
├── eda_distributions.png  # Feature distributions
├── eda_heatmap.png        # Correlation heatmap
└── requirements.txt
```

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/Pradyumn-06/Water-Quality-Prediction-and-Analysis-App.git
cd Water-Quality-Prediction-and-Analysis-App
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS / Linux
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

If `requirements.txt` is incomplete, install the packages directly:

```bash
pip install flask pandas numpy scikit-learn joblib matplotlib seaborn
```

### 4. Run the app

```bash
python app.py
```

On the first run the app trains the models, which takes a minute or two, and saves the best one to `water_model_v2.pkl`. Later runs load the saved model and start quickly.

### 5. Open in the browser

Go to **http://127.0.0.1:5000**

## How to Use

1. Enter the water test values in the form. Blank fields are filled with typical dataset values.
2. Click **Analyze Water**.
3. The page shows whether the water is potable, the probability, and the model's test accuracy.

## Model Performance

This dataset is noisy and has many missing values, so test accuracy is typically around **65-70%**. About 61% of samples are "not potable", so the model is only modestly better than always guessing the majority class. Treat predictions as a demonstration of the machine learning workflow, not as a safety test.

## Disclaimer

This project is for educational purposes only. **Do not use it to decide whether real drinking water is safe.** Use certified laboratory testing for that.

## Possible Improvements

- Feature engineering (ratios between chemical values)
- KNN imputation for missing values
- Confusion matrix, precision, recall and F1 on the results page
- Deployment to a cloud platform such as Render

## Author

**Pradyumn** · [GitHub](https://github.com/Pradyumn-06)
