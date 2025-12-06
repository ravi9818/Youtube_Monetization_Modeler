# run_pipeline.py
import pandas as pd
import numpy as np
from pathlib import Path
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer, OrdinalEncoder
from sklearn.linear_model import LinearRegression, Ridge, ElasticNet
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# -------------------------------------------------
# 1. DEFINE DIRECTORIES (NO MORE ERRORS)
# -------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset" / "youtube_ad_revenue_dataset.csv"
OUT_DIR = BASE_DIR / "outputs"
OUT_DIR.mkdir(exist_ok=True)

# -------------------------------------------------
# 2. LOAD DATASET
# -------------------------------------------------
print("Loading dataset from:", DATA_PATH)
df = pd.read_csv(DATA_PATH)

print("Dataset Shape:", df.shape)
df.head().to_csv(OUT_DIR / "head.csv", index=False)

# -------------------------------------------------
# 3. FEATURE ENGINEERING
# -------------------------------------------------
df['date'] = pd.to_datetime(df['date'], errors='coerce')
max_date = df['date'].max()

df['days_since_upload'] = (max_date - df['date']).dt.total_seconds() / (3600*24)
df['days_since_upload'] = df['days_since_upload'].fillna(df['days_since_upload'].median())

df['engagement'] = (df['likes'] + df['comments']) / df['views'].replace(0, np.nan)
df['engagement'] = df['engagement'].fillna(0)

df['likes_per_view'] = df['likes'] / df['views'].replace(0, np.nan)
df['likes_per_view'] = df['likes_per_view'].fillna(0)

df['view_velocity'] = df['views'] / (df['days_since_upload'].replace(0, 1))

# -------------------------------------------------
# 4. SELECT FEATURES
# -------------------------------------------------
features = [
    'views','likes','comments','watch_time_minutes','video_length_minutes',
    'subscribers','category','device',
    'days_since_upload','engagement','likes_per_view','view_velocity'
]

X = df[features]
y = df['ad_revenue_usd']

# -------------------------------------------------
# 5. TRAIN-TEST SPLIT
# -------------------------------------------------
X_train, X_test, y_train_raw, y_test_raw = train_test_split(
    X, y, test_size=0.2, random_state=42
)

y_train = np.log1p(y_train_raw)
y_test = np.log1p(y_test_raw)

# -------------------------------------------------
# 6. PREPROCESSING PIPELINE
# -------------------------------------------------
cat_cols = X.select_dtypes(include=['object']).columns.tolist()
num_cols = [c for c in X.columns if c not in cat_cols]

cat_cardinality = {c: X[c].nunique() for c in cat_cols}
onehot_cols = [c for c in cat_cols if cat_cardinality[c] <= 20]
ordinal_cols = [c for c in cat_cols if cat_cardinality[c] > 20]

num_pipe = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('log', FunctionTransformer(np.log1p, validate=False)),
    ('scaler', StandardScaler())
])

ohe_pipe = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('ohe', OneHotEncoder(handle_unknown='ignore'))
])

ord_pipe = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('ord', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', num_pipe, num_cols),
        ('ohe', ohe_pipe, onehot_cols),
        ('ord', ord_pipe, ordinal_cols),
    ],
    remainder='drop'
)

# -------------------------------------------------
# 7. MODEL TRAINING WITH CV
# -------------------------------------------------
models = {
    "Linear": LinearRegression(),
    "Ridge": Ridge(),
    "ElasticNet": ElasticNet(max_iter=5000),
    "RandomForest": RandomForestRegressor(n_estimators=200),
    "HGB": HistGradientBoostingRegressor()
}

cv = KFold(n_splits=3, shuffle=True, random_state=42)

results = []
for name, model in models.items():
    pipe = Pipeline([('preprocess', preprocessor), ('model', model)])

    rmse_scores = -cross_val_score(pipe, X_train, y_train,
                                   scoring='neg_root_mean_squared_error',
                                   cv=cv)

    r2_scores = cross_val_score(pipe, X_train, y_train, scoring='r2', cv=cv)

    results.append([name, rmse_scores.mean(), r2_scores.mean()])

results_df = pd.DataFrame(results, columns=['Model', 'RMSE_log', 'R2_log'])
results_df.to_csv(OUT_DIR/"cv_results.csv", index=False)

best_model_name = results_df.sort_values("RMSE_log").iloc[0]["Model"]
best_model = models[best_model_name]

print("\nBest Model:", best_model_name)

# -------------------------------------------------
# 8. TRAIN FINAL MODEL
# -------------------------------------------------
final_pipeline = Pipeline([
    ('preprocess', preprocessor),
    ('model', best_model)
])

final_pipeline.fit(X_train, y_train)

# -------------------------------------------------
# 9. EVALUATE
# -------------------------------------------------
y_pred_log = final_pipeline.predict(X_test)
y_pred = np.expm1(y_pred_log)

test_r2 = r2_score(y_test_raw, y_pred)
test_rmse = np.sqrt(mean_squared_error(y_test_raw, y_pred))
test_mae = mean_absolute_error(y_test_raw, y_pred)

metrics = pd.DataFrame([{
    "Model": best_model_name,
    "R2": test_r2,
    "RMSE": test_rmse,
    "MAE": test_mae
}])

metrics.to_csv(OUT_DIR/"test_metrics.csv", index=False)

print("\nTest Results Saved.")

# -------------------------------------------------
# 10. SAVE MODEL
# -------------------------------------------------
joblib.dump(final_pipeline, OUT_DIR/"final_model.pkl")

print("\nModel saved at: outputs/final_model.pkl")
print("Pipeline execution completed successfully!")
