# PricePredict 🏠

A Machine Learning project that predicts house prices using **Linear Regression** based on property features.

## 📌 Problem Statement

Two homes with the same area can differ in layout and parking. A simple additive model estimates a continuous value from those differences while leaving neighbourhood and amenity effects open for study.

## 🎯 Project Objective

To build a regression model that predicts house prices using property-related features.

## 📊 Dataset Information

- Total Records: 545
- Total Columns: 13
- Input Features: 12
- Target Column: `price`
- Missing Values: 0

### Features Used

- area
- bedrooms
- bathrooms
- stories
- mainroad
- guestroom
- basement
- hotwaterheating
- airconditioning
- parking
- prefarea
- furnishingstatus

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib

## ⚙️ Machine Learning Workflow

1. Load dataset using Pandas.
2. Explore and inspect the dataset.
3. Separate input features and target.
4. Split data into training and testing sets.
5. Encode categorical features using OneHotEncoder.
6. Build a Pipeline with Linear Regression.
7. Train the model.
8. Evaluate model performance.
9. Save the trained model.
10. Predict house prices using user input.

## 📈 Model Performance

| Metric | Result |
|---|---:|
| Mean Absolute Error (MAE) | 970043.40 |
| R² Score | 0.6529 |

## 📁 Project Structure

```text
PricePredict/
│
├── assets/
├── data/
│   ├── raw/
│   │   └── dataset.csv
│   └── processed/
│
├── models/
│   └── house_price_model.pkl
│
├── notebooks/
├── reports/
│   └── figures/
│
├── src/
│   ├── __init__.py
│   ├── load_data.py
│   ├── train.py
│   └── predict.py
│
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

## 🚀 How to Run

### 1. Clone the repository

```bash
git clone YOUR_REPOSITORY_URL
```

### 2. Navigate to the project

```bash
cd PricePredict
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the environment (Windows PowerShell)

```powershell
.venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Train the model

```bash
python main.py
```

### 7. Predict house price

```bash
python src/predict.py
```

## 🔮 Sample Prediction

Example input:

- Area: 6000
- Bedrooms: 5
- Bathrooms: 3
- Stories: 2
- Parking: 2

Predicted House Price: 8787198.49

*This is an example prediction from the trained model, not a guaranteed market price.*

## 👨‍💻 Author

Abhay Kolhe

## 📌 Future Improvements

- Improve model accuracy.
- Perform feature engineering.
- Compare multiple regression algorithms.
- Add data visualizations.
- Build a web interface using FastAPI.

---

**PricePredict — Machine Learning House Price Prediction Project**