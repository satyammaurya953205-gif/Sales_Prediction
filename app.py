import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(
    page_title="Sales Prediction & Analysis System",
    layout="wide",
)

DEFAULT_FILE_NAME = "Sample - Superstore.csv"

REQUIRED_COLUMNS = ["Order Date", "Sales"]


@st.cache_data(show_spinner=False)
def load_csv(file_or_path):
    try:
        try:
            df = pd.read_csv(file_or_path, encoding="cp1252")
        except UnicodeDecodeError:
            df = pd.read_csv(file_or_path, encoding="utf-8")
        return df, None
    except FileNotFoundError:
        return None, "File not found. Please upload a valid CSV file."
    except pd.errors.EmptyDataError:
        return None, "The uploaded file is empty."
    except Exception as e:
        return None, f"Could not read the file. Error: {e}"


def check_required_columns(df):
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    return missing


@st.cache_data(show_spinner=False)
def clean_data(df):
    df = df.copy()
    notes = []

    if "Order Date" in df.columns:
        before_na = df["Order Date"].isna().sum()
        df["Order Date"] = pd.to_datetime(df["Order Date"], errors="coerce")
        after_na = df["Order Date"].isna().sum()
        if after_na > before_na:
            notes.append(
                f"{after_na - before_na} row(s) had an invalid Order Date and were flagged."
            )

    if "Ship Date" in df.columns:
        df["Ship Date"] = pd.to_datetime(df["Ship Date"], errors="coerce")

    rows_before = len(df)
    if "Sales" in df.columns:
        df = df[df["Sales"].notna()]
    if "Order Date" in df.columns:
        df = df[df["Order Date"].notna()]
    rows_after_na_drop = len(df)
    if rows_before != rows_after_na_drop:
        notes.append(
            f"{rows_before - rows_after_na_drop} row(s) with missing Sales/Order Date were removed."
        )

    dup_count = df.duplicated().sum()
    if dup_count > 0:
        df = df.drop_duplicates()
        notes.append(f"{dup_count} duplicate row(s) were removed.")

    if "Sales" in df.columns:
        invalid_sales = (df["Sales"] <= 0).sum()
        if invalid_sales > 0:
            df = df[df["Sales"] > 0]
            notes.append(f"{invalid_sales} row(s) with zero/negative Sales were removed.")

    return df, notes


def add_date_features(df):
    df = df.copy()
    df["Year"] = df["Order Date"].dt.year
    df["Month"] = df["Order Date"].dt.month
    df["Day"] = df["Order Date"].dt.day
    df["DayOfWeek"] = df["Order Date"].dt.dayofweek  # Monday=0 ... Sunday=6
    return df


CANDIDATE_CATEGORICAL_FEATURES = ["Category", "Sub-Category", "Region", "Segment"]
CANDIDATE_NUMERIC_FEATURES = ["Quantity", "Discount"]
DATE_FEATURES = ["Year", "Month", "Day", "DayOfWeek"]


def get_available_features(df):
    cat_features = [c for c in CANDIDATE_CATEGORICAL_FEATURES if c in df.columns]
    num_features = [c for c in CANDIDATE_NUMERIC_FEATURES if c in df.columns]
    return cat_features, num_features


@st.cache_resource(show_spinner=False)
def train_model(df):
    cat_features, num_features = get_available_features(df)

    data = df.sort_values("Order Date").reset_index(drop=True)
    data = add_date_features(data)

    feature_cols = DATE_FEATURES + num_features + cat_features
    X = pd.get_dummies(data[feature_cols], columns=cat_features, drop_first=True)
    y = data["Sales"]

    split_index = int(len(data) * 0.8)
    X_train, X_test = X.iloc[:split_index], X.iloc[split_index:]
    y_train, y_test = y.iloc[:split_index], y.iloc[split_index:]
    dates_test = data["Order Date"].iloc[split_index:]

    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    metrics = {
        "MAE": mean_absolute_error(y_test, y_pred),
        "MSE": mean_squared_error(y_test, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_test, y_pred)),
        "R2": r2_score(y_test, y_pred),
    }

    result = {
        "model": model,
        "feature_columns": list(X.columns),
        "cat_features": cat_features,
        "num_features": num_features,
        "X_test": X_test,
        "y_test": y_test,
        "y_pred": y_pred,
        "dates_test": dates_test,
        "metrics": metrics,
    }
    return result


def build_future_feature_row(order_date, cat_values, num_values, feature_columns, cat_features, num_features):
    row = {
        "Year": order_date.year,
        "Month": order_date.month,
        "Day": order_date.day,
        "DayOfWeek": order_date.weekday(),
    }
    for col in num_features:
        row[col] = num_values[col]
    for col in cat_features:
        row[col] = cat_values[col]

    row_df = pd.DataFrame([row])
    row_df = pd.get_dummies(row_df, columns=cat_features, drop_first=True)

    row_df = row_df.reindex(columns=feature_columns, fill_value=0)
    return row_df


st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Go to",
    [
        "Dataset Upload",
        "Dashboard",
        "Sales Analysis",
        "Visualizations",
        "Prediction",
        "Model Performance",
    ],
)

st.title("Sales Prediction & Analysis System")
st.caption("A Superstore sales analysis and Linear Regression prediction mini project")

if page == "Dataset Upload":
    st.header("Dataset Overview")

    uploaded_file = st.file_uploader("Upload the Superstore CSV file", type=["csv"])

    if uploaded_file is not None:
        raw_df, error = load_csv(uploaded_file)
        source_label = uploaded_file.name
    else:
        st.info(f"No file uploaded. Using the bundled sample file: {DEFAULT_FILE_NAME}")
        default_path = os.path.join(os.path.dirname(__file__), DEFAULT_FILE_NAME)
        raw_df, error = load_csv(default_path)
        source_label = DEFAULT_FILE_NAME

    if error:
        st.error(error)
    elif raw_df is None or raw_df.empty:
        st.error("The dataset is empty. Please upload a valid CSV file with data.")
    else:
        missing_cols = check_required_columns(raw_df)
        if missing_cols:
            st.error(
                "This dataset is missing required column(s): "
                + ", ".join(missing_cols)
                + ". Please upload a Superstore-style CSV with 'Order Date' and 'Sales' columns."
            )
        else:
            st.success(f"Loaded '{source_label}' successfully.")

            st.subheader("Preview")
            st.dataframe(raw_df.head(10), use_container_width=True)

            col1, col2, col3 = st.columns(3)
            col1.metric("Rows", raw_df.shape[0])
            col2.metric("Columns", raw_df.shape[1])
            col3.metric("Duplicate Records", int(raw_df.duplicated().sum()))

            st.subheader("Column Names & Data Types")
            dtype_df = pd.DataFrame({
                "Column": raw_df.columns,
                "Data Type": raw_df.dtypes.astype(str).values,
            })
            st.dataframe(dtype_df, use_container_width=True)

            st.subheader("Missing Values per Column")
            missing_df = raw_df.isna().sum().reset_index()
            missing_df.columns = ["Column", "Missing Values"]
            st.dataframe(missing_df, use_container_width=True)

            # Clean the data and store it in session_state so other pages can use it.
            cleaned_df, notes = clean_data(raw_df)
            st.session_state["cleaned_df"] = cleaned_df

            st.subheader("Data Cleaning Summary")
            if notes:
                for note in notes:
                    st.write("- " + note)
            else:
                st.write("No cleaning was necessary. The data was already valid.")
            st.write(f"Rows available for analysis after cleaning: {len(cleaned_df)}")

elif "cleaned_df" not in st.session_state:
    default_path = os.path.join(os.path.dirname(__file__), DEFAULT_FILE_NAME)
    raw_df, error = load_csv(default_path)
    if error or raw_df is None or raw_df.empty:
        st.warning("Please go to the 'Dataset Upload' page first and upload a CSV file.")
        st.stop()
    missing_cols = check_required_columns(raw_df)
    if missing_cols:
        st.error(
            "This dataset is missing required column(s): " + ", ".join(missing_cols)
        )
        st.stop()
    cleaned_df, notes = clean_data(raw_df)
    st.session_state["cleaned_df"] = cleaned_df

df = st.session_state.get("cleaned_df")

if df is not None and df.empty:
    st.warning("The cleaned dataset has no rows left to analyze. Please upload a different file.")
    st.stop()

if page == "Dashboard":
    st.header("Key Sales Metrics")

    total_sales = df["Sales"].sum()
    avg_sales = df["Sales"].mean()
    max_sales = df["Sales"].max()
    min_sales = df["Sales"].min()
    num_orders = df["Order ID"].nunique() if "Order ID" in df.columns else len(df)

    row1 = st.columns(4)
    row1[0].metric("Total Sales", f"₹{total_sales:,.2f}")
    row1[1].metric("Average Sales", f"₹{avg_sales:,.2f}")
    row1[2].metric("Maximum Sales", f"₹{max_sales:,.2f}")
    row1[3].metric("Minimum Sales", f"₹{min_sales:,.2f}")

    row2 = st.columns(4)
    if "Quantity" in df.columns:
        row2[0].metric("Total Quantity Sold", int(df["Quantity"].sum()))
    if "Profit" in df.columns:
        row2[1].metric("Total Profit", f"₹{df['Profit'].sum():,.2f}")
    row2[2].metric("Number of Orders", num_orders)
    row2[3].metric("Number of Records", len(df))

    st.subheader("Dataset Snapshot")
    st.dataframe(df.head(10), use_container_width=True)

elif page == "Sales Analysis":
    st.header("Sales Analysis")

    st.subheader("Descriptive Statistics for Sales")
    st.dataframe(df["Sales"].describe().to_frame(), use_container_width=True)

    if "Category" in df.columns:
        st.subheader("Sales by Category")
        cat_sales = df.groupby("Category")["Sales"].sum().sort_values(ascending=False)
        st.dataframe(cat_sales.reset_index(), use_container_width=True)

    if "Region" in df.columns:
        st.subheader("Sales by Region")
        region_sales = df.groupby("Region")["Sales"].sum().sort_values(ascending=False)
        st.dataframe(region_sales.reset_index(), use_container_width=True)

    if "Segment" in df.columns:
        st.subheader("Sales by Segment")
        seg_sales = df.groupby("Segment")["Sales"].sum().sort_values(ascending=False)
        st.dataframe(seg_sales.reset_index(), use_container_width=True)

elif page == "Visualizations":
    st.header("Sales Visualizations")

    dfv = add_date_features(df)

    # 1. Sales over time
    st.subheader("1. Sales Over Time")
    daily_sales = dfv.groupby("Order Date")["Sales"].sum().sort_index()
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(daily_sales.index, daily_sales.values, color="steelblue", linewidth=0.8)
    ax.set_xlabel("Order Date")
    ax.set_ylabel("Sales")
    ax.set_title("Sales Over Time")
    st.pyplot(fig)

    # 2. Monthly sales
    st.subheader("2. Monthly Sales")
    monthly_sales = dfv.groupby(["Year", "Month"])["Sales"].sum().reset_index()
    monthly_sales["Period"] = (
        monthly_sales["Year"].astype(str) + "-" + monthly_sales["Month"].astype(str).str.zfill(2)
    )
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(monthly_sales["Period"], monthly_sales["Sales"], marker="o", color="darkorange")
    ax.set_xticks(monthly_sales["Period"][::3])
    ax.set_xticklabels(monthly_sales["Period"][::3], rotation=45, ha="right")
    ax.set_xlabel("Month")
    ax.set_ylabel("Sales")
    ax.set_title("Monthly Sales")
    st.pyplot(fig)

    # 3. Yearly sales
    st.subheader("3. Yearly Sales")
    yearly_sales = dfv.groupby("Year")["Sales"].sum()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(yearly_sales.index.astype(str), yearly_sales.values, color="seagreen")
    ax.set_xlabel("Year")
    ax.set_ylabel("Sales")
    ax.set_title("Yearly Sales")
    st.pyplot(fig)

    # 4. Category-wise sales
    if "Category" in df.columns:
        st.subheader("4. Category-wise Sales")
        cat_sales = df.groupby("Category")["Sales"].sum().sort_values(ascending=False)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(cat_sales.index, cat_sales.values, color="mediumpurple")
        ax.set_xlabel("Category")
        ax.set_ylabel("Sales")
        ax.set_title("Category-wise Sales")
        st.pyplot(fig)

    # 5. Sub-category-wise sales
    if "Sub-Category" in df.columns:
        st.subheader("5. Sub-Category-wise Sales")
        subcat_sales = df.groupby("Sub-Category")["Sales"].sum().sort_values(ascending=False)
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.barh(subcat_sales.index, subcat_sales.values, color="teal")
        ax.set_xlabel("Sales")
        ax.set_ylabel("Sub-Category")
        ax.set_title("Sub-Category-wise Sales")
        ax.invert_yaxis()
        st.pyplot(fig)

    # 6. Region-wise sales
    if "Region" in df.columns:
        st.subheader("6. Region-wise Sales")
        region_sales = df.groupby("Region")["Sales"].sum().sort_values(ascending=False)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(region_sales.index, region_sales.values, color="indianred")
        ax.set_xlabel("Region")
        ax.set_ylabel("Sales")
        ax.set_title("Region-wise Sales")
        st.pyplot(fig)

    # 7. State-wise sales
    if "State" in df.columns:
        st.subheader("7. State-wise Sales (Top 15)")
        state_sales = df.groupby("State")["Sales"].sum().sort_values(ascending=False).head(15)
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.barh(state_sales.index, state_sales.values, color="goldenrod")
        ax.set_xlabel("Sales")
        ax.set_ylabel("State")
        ax.set_title("Top 15 States by Sales")
        ax.invert_yaxis()
        st.pyplot(fig)

    # 8. Top 10 products by sales
    if "Product Name" in df.columns:
        st.subheader("8. Top 10 Products by Sales")
        top_products = df.groupby("Product Name")["Sales"].sum().sort_values(ascending=False).head(10)
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.barh(top_products.index, top_products.values, color="slateblue")
        ax.set_xlabel("Sales")
        ax.set_ylabel("Product")
        ax.set_title("Top 10 Products by Sales")
        ax.invert_yaxis()
        st.pyplot(fig)

    # 9. Profit vs Sales
    if "Profit" in df.columns:
        st.subheader("9. Profit vs Sales")
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.scatter(df["Sales"], df["Profit"], alpha=0.4, s=12, color="crimson")
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xlabel("Sales")
        ax.set_ylabel("Profit")
        ax.set_title("Profit vs Sales")
        st.pyplot(fig)

elif page == "Prediction":
    st.header("Machine Learning Prediction")

    st.write(
        "A **Linear Regression** model is trained to predict `Sales` using time-based "
        "features (Year, Month, Day, Day of Week) along with other available order "
        "details such as Category, Region, Quantity, and Discount."
    )

    with st.spinner("Training the model..."):
        result = train_model(df)
    st.session_state["model_result"] = result

    st.success("Model trained successfully using a time-aware 80/20 split.")
    st.write(
        f"Training rows: {len(df) - len(result['y_test'])}  |  "
        f"Testing rows: {len(result['y_test'])} (most recent orders, kept aside to avoid data leakage)"
    )

    st.subheader("Future Sales Prediction")
    st.write("Select a future date and order details to estimate expected Sales.")

    cat_features = result["cat_features"]
    num_features = result["num_features"]

    with st.form("future_prediction_form"):
        future_date = st.date_input("Select a future date")

        cat_values = {}
        for col in cat_features:
            options = sorted(df[col].dropna().unique().tolist())
            cat_values[col] = st.selectbox(col, options)

        num_values = {}
        for col in num_features:
            default_val = float(df[col].median())
            num_values[col] = st.number_input(col, value=default_val)

        submitted = st.form_submit_button("Predict Sales")

    if submitted:
        row_df = build_future_feature_row(
            order_date=future_date,
            cat_values=cat_values,
            num_values=num_values,
            feature_columns=result["feature_columns"],
            cat_features=cat_features,
            num_features=num_features,
        )
        prediction = result["model"].predict(row_df)[0]
        prediction = max(prediction, 0)  # Sales cannot be negative

        st.metric("Predicted Sales", f"₹{prediction:,.2f}")
        st.caption(
            "This is a model-based estimate from a simple Linear Regression model, "
            "not a guaranteed result. Real sales depend on many factors this "
            "beginner-level model does not capture."
        )

elif page == "Model Performance":
    st.header("Model Performance")

    if "model_result" not in st.session_state:
        with st.spinner("Training the model..."):
            st.session_state["model_result"] = train_model(df)
    result = st.session_state["model_result"]
    metrics = result["metrics"]

    st.subheader("Evaluation Metrics")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("MAE", f"{metrics['MAE']:.2f}")
    m2.metric("MSE", f"{metrics['MSE']:.2f}")
    m3.metric("RMSE", f"{metrics['RMSE']:.2f}")
    m4.metric("R² Score", f"{metrics['R2']:.3f}")

    st.subheader("What do these metrics mean?")
    st.markdown(
    )

    st.subheader("Actual Sales vs Predicted Sales")
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(result["dates_test"].values, result["y_test"].values, label="Actual Sales", color="steelblue")
    ax.plot(result["dates_test"].values, result["y_pred"], label="Predicted Sales", color="darkorange", alpha=0.8)
    ax.set_xlabel("Order Date")
    ax.set_ylabel("Sales")
    ax.set_title("Actual vs Predicted Sales (Test Period)")
    ax.legend()
    st.pyplot(fig)

    st.subheader("Actual vs Predicted (Scatter View)")
    fig2, ax2 = plt.subplots(figsize=(6, 6))
    ax2.scatter(result["y_test"], result["y_pred"], alpha=0.4, s=12, color="teal")
    max_val = max(result["y_test"].max(), result["y_pred"].max())
    ax2.plot([0, max_val], [0, max_val], color="red", linestyle="--", linewidth=1, label="Perfect Prediction")
    ax2.set_xlabel("Actual Sales")
    ax2.set_ylabel("Predicted Sales")
    ax2.set_title("Actual vs Predicted Sales")
    ax2.legend()
    st.pyplot(fig2)
