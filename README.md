# Sales Prediction & Analysis System

## 1. Project Title
**Sales Prediction & Analysis System using the Superstore Dataset**

## 2. Project Objective
To analyze historical retail sales data from the Superstore dataset and build
a simple Machine Learning model that can predict Sales, presented through an
interactive Streamlit dashboard.

## 3. Problem Statement
Retail businesses generate large amounts of transactional sales data but
often struggle to turn it into useful insights. This project addresses that
by:
- Cleaning and exploring the Superstore sales dataset.
- Visualizing sales trends across time, products, and regions.
- Training a Linear Regression model to predict Sales based on order details.
- Allowing a user to estimate Sales for a future date through a simple form.

## 4. Dataset Description
File: `Sample - Superstore.csv` (9,994 rows, 21 columns)

| Column | Description |
|---|---|
| Row ID | Unique row identifier |
| Order ID | Unique order identifier |
| Order Date | Date the order was placed (used for time-based analysis) |
| Ship Date | Date the order was shipped |
| Ship Mode | Shipping method |
| Customer ID / Customer Name | Customer details |
| Segment | Customer segment (Consumer, Corporate, Home Office) |
| Country / City / State / Postal Code / Region | Location details |
| Product ID / Category / Sub-Category / Product Name | Product details |
| **Sales** | **Target variable** — revenue from the order line |
| Quantity | Units sold |
| Discount | Discount applied |
| Profit | Profit earned |

The dataset has no missing values and no duplicate rows in its original
form, but the app still checks for and safely handles both, in case a
different file is uploaded.

## 5. Features
- Upload your own CSV or use the bundled sample file.
- Automatic data cleaning: datetime conversion, duplicate removal, invalid
  value handling.
- KPI dashboard: Total Sales, Average Sales, Max/Min Sales, Total Quantity,
  Total Profit, Number of Orders.
- Nine Matplotlib visualizations covering time trends, products, categories,
  and regions.
- Linear Regression model to predict Sales.
- Model evaluation with MAE, MSE, RMSE, and R² Score, explained in plain
  language.
- Future Sales Prediction form for an estimated Sales value on a chosen date.

## 6. Technologies Used
- Python
- Pandas, NumPy — data handling
- Matplotlib — visualization
- Scikit-learn — Linear Regression model and evaluation metrics
- Streamlit — interactive web dashboard

## 7. Machine Learning Algorithm
**Linear Regression** is used to predict `Sales`.

**Features used:**
- Time-based features derived from `Order Date`: Year, Month, Day, Day of Week
- Numeric features (if present): Quantity, Discount
- Categorical features (if present, one-hot encoded): Category, Sub-Category,
  Region, Segment

**Target:** `Sales`

**Train/Test Split:** The data is sorted by `Order Date` and split
chronologically — the oldest 80% of orders are used for training and the
most recent 20% are used for testing. This is a *time-aware* split. A random
split was avoided because it would let the model "see" future orders during
training, which is a form of data leakage on time-series-like data.

## 8. Project Structure
```text
Sales_Prediction/
│
├── app.py
├── Sample - Superstore.csv
├── requirements.txt
└── README.md
```

## 9. Installation (Windows)

1. Install Python 3.9+ from python.org if not already installed.
2. Open **Command Prompt** and navigate to the project folder:
   ```bash
   cd path\to\Sales_Prediction
   ```
3. (Recommended) Create and activate a virtual environment:
   ```bash
   python -m venv venv
   venv\Scripts\activate
   ```
4. Install the required libraries:
   ```bash
   pip install -r requirements.txt
   ```

## 10. How to Run

From inside the `Sales_Prediction` folder, run:
```bash
streamlit run app.py
```
This will open the app automatically in your browser
(usually at `http://localhost:8501`). If it does not open automatically,
copy that URL into your browser manually.

## 11. How Sales Prediction Works
1. The app reads `Order Date` and converts it into four numeric features:
   Year, Month, Day, and Day of Week, since a raw date cannot be used
   directly by a regression model.
2. It combines these with other useful order details already present in the
   dataset, such as Category, Region, Quantity, and Discount.
3. Categorical columns are converted into numeric 0/1 columns using
   one-hot encoding, since Linear Regression only works with numbers.
4. A Linear Regression model learns the relationship between these features
   and the historical Sales values.
5. On the **Prediction** page, the user picks a future date and fills in
   order details (category, region, quantity, discount). The app builds the
   same kind of feature row and asks the trained model to estimate the Sales
   value.
6. The result is clearly labeled as a **model-based estimate**, not a
   guaranteed outcome — a simple Linear Regression model on historical
   averages cannot account for future market changes, promotions, or
   unforeseen events.

## 12. Model Evaluation
The **Model Performance** page reports:
- **MAE** — average absolute prediction error, in the same unit as Sales.
- **MSE** — average squared prediction error (penalizes large errors more).
- **RMSE** — square root of MSE, back in Sales units, easy to interpret.
- **R² Score** — proportion of variation in Sales explained by the model
  (closer to 1 is better).

It also shows an **Actual vs Predicted Sales** line chart over the test
period, and a scatter plot comparing actual vs predicted values against a
perfect-prediction reference line.

## 13. Screenshots
*(Add screenshots of the Dashboard, Visualizations, and Prediction pages
here before submission.)*

- Dashboard page: `screenshots/dashboard.png`
- Visualizations page: `screenshots/visualizations.png`
- Prediction page: `screenshots/prediction.png`
- Model Performance page: `screenshots/model_performance.png`

## 14. Future Improvements
- Try more advanced models (Random Forest, Gradient Boosting) and compare
  performance against Linear Regression.
- Add rolling/lag-based time-series features for a more realistic forecast.
- Add hyperparameter tuning and cross-validation.
- Deploy the app online (e.g., Streamlit Community Cloud) for public access.
- Add export options (download charts/predictions as PDF or Excel).

## 15. Conclusion
This project demonstrates a complete, beginner-friendly data analysis and
machine learning pipeline: loading and cleaning real-world retail data,
visualizing sales patterns, and building an interpretable Linear Regression
model to estimate future sales — all wrapped in an interactive Streamlit
dashboard suitable for a college mini project demonstration.
