import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectFromModel
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from datetime import timedelta

# 1. Data Loading and Aggregation
print("Loading data...")
df = pd.read_csv('data/full_grouped.csv')
df['Date'] = pd.to_datetime(df['Date'])

# Aggregate globally
global_df = df.groupby('Date')['Confirmed'].sum().reset_index()
global_df = global_df.sort_values('Date')

# Calculate New Cases (Daily Difference)
global_df['New_cases'] = global_df['Confirmed'].diff().fillna(0)

print(f"Data range: {global_df['Date'].min()} to {global_df['Date'].max()}")

# 2. Feature Engineering
def create_features(data, target_col='New_cases', lags=[1, 2, 3, 7, 14]):
    df_feat = data.copy()
    
    # Lag features
    for lag in lags:
        df_feat[f'lag_{lag}'] = df_feat[target_col].shift(lag)
    
    # Date features
    df_feat['DayOfYear'] = df_feat['Date'].dt.dayofyear
    df_feat['WeekOfYear'] = df_feat['Date'].dt.isocalendar().week.astype(int)
    df_feat['Month'] = df_feat['Date'].dt.month
    df_feat['DayOfWeek'] = df_feat['Date'].dt.dayofweek
    
    return df_feat.dropna()

# Create features on New_cases
lags = [1, 2, 3, 4, 5, 6, 7, 10, 14, 21, 30]
df_supervised = create_features(global_df, target_col='New_cases', lags=lags)

print(f"Transformed data shape: {df_supervised.shape}")

# Split features and target
X = df_supervised.drop(['Date', 'Confirmed', 'New_cases'], axis=1)
y = df_supervised['New_cases']
dates = df_supervised['Date']

# 3. Model Comparison (Train/Test Split)
# Split validation set (last 27 days - July 2020)
val_size = 27 
X_train, X_val = X.iloc[:-val_size], X.iloc[-val_size:]
y_train, y_val = y.iloc[:-val_size], y.iloc[-val_size:]
dates_val = dates.iloc[-val_size:]

print(f"Training set: {X_train.shape}, Validation set: {X_val.shape}")

# Scale features (Required for KNN)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)

# Define Models
models = {
    "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
    "KNN": KNeighborsRegressor(n_neighbors=5)
}

results = {}

print("\n--- Model Evaluation (Validation on July 2020) ---")
for name, model in models.items():
    if name == "KNN":
        model.fit(X_train_scaled, y_train)
        preds = model.predict(X_val_scaled)
    else:
        model.fit(X_train, y_train)
        preds = model.predict(X_val)
        
    mae = mean_absolute_error(y_val, preds)
    rmse = np.sqrt(mean_squared_error(y_val, preds))
    r2 = r2_score(y_val, preds)
    
    results[name] = {'R2': r2, 'MAE': mae, 'RMSE': rmse}
    print(f"{name}: R2={r2:.4f}, MAE={mae:.2f}, RMSE={rmse:.2f}")

with open('metrics.txt', 'w') as f:
    for name, metrics in results.items():
        f.write(f"{name}: R2={metrics['R2']:.4f}, MAE={metrics['MAE']:.2f}, RMSE={metrics['RMSE']:.2f}\n")


# 4. Feature Selection & Analysis
print("\n--- Feature Analysis: MAE vs Number of Features ---")

# Rank features using RF
rf_selector = RandomForestRegressor(n_estimators=100, random_state=42)
rf_selector.fit(X, y)
importances = rf_selector.feature_importances_
indices = np.argsort(importances)[::-1]
ranked_features = X.columns[indices]

print("Feature Ranking:", ranked_features.tolist())

# Analyze performance vs number of features
n_features_list = range(1, len(ranked_features) + 1)
rf_mae = []
knn_mae = []

for n in n_features_list:
    subset_feats = ranked_features[:n]
    
    # Train/Val split with subset
    X_tr_sub = X_train[subset_feats]
    X_val_sub = X_val[subset_feats]
    
    # Scaled versions for KNN
    scaler_sub = StandardScaler()
    X_tr_sub_scaled = scaler_sub.fit_transform(X_tr_sub)
    X_val_sub_scaled = scaler_sub.transform(X_val_sub)
    
    # RF
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_tr_sub, y_train)
    rf_pred = rf.predict(X_val_sub)
    rf_mae.append(mean_absolute_error(y_val, rf_pred))
    
    # KNN
    knn = KNeighborsRegressor(n_neighbors=5)
    knn.fit(X_tr_sub_scaled, y_train)
    knn_pred = knn.predict(X_val_sub_scaled)
    knn_mae.append(mean_absolute_error(y_val, knn_pred))

# Plot Feature Analysis
plt.figure(figsize=(10, 6))
plt.plot(n_features_list, rf_mae, marker='o', label='Random Forest MAE')
plt.plot(n_features_list, knn_mae, marker='s', label='KNN MAE')
plt.xlabel('Number of Features')
plt.ylabel('Mean Absolute Error (New Cases)')
plt.title('Feature Analysis: Model Performance vs Feature Count')
plt.legend()
plt.grid(True)
plt.savefig('feature_analysis.png')
print("Feature analysis plot saved to feature_analysis.png")

# Use optimal features for final model (Min MAE to be safe, or just top N)
# For consistency with previous steps, we'll keep using the SelectFromModel approach or just take the best N from this analysis.
# Let's use the features that minimize RF MAE.
best_n = np.argmin(rf_mae) + 1
selected_feat = ranked_features[:best_n]
print(f"Optimal number of features (RF): {best_n}")
print("Selected Features:", selected_feat.tolist())

# 5. Final Training for Prediction (Full Data)
# We will use Random Forest as it's generally more robust for this, 
# but could switch based on metrics. Sticking to RF for the final plot as originally planned unless KNN is significantly better.
# For simplicity, using RF for the long term forecast.

final_model = RandomForestRegressor(n_estimators=100, random_state=42)
final_model.fit(X[selected_feat], y)

# 6. Recursive Prediction for 2021
print("Generating predictions for 2021 with Random Forest...")

last_date = global_df['Date'].max()
end_date = pd.to_datetime('2021-12-31')
current_date = last_date + timedelta(days=1)

# Initialize data container with historical data
history = global_df.copy()

future_dates = []
predictions_new_cases = []

while current_date <= end_date:
    # 1. Date features
    day_of_year = current_date.dayofyear
    week_of_year = current_date.isocalendar().week
    month = current_date.month
    day_of_week = current_date.dayofweek
    
    row_feats = {}
    row_feats['DayOfYear'] = day_of_year
    row_feats['WeekOfYear'] = week_of_year
    row_feats['Month'] = month
    row_feats['DayOfWeek'] = day_of_week
    
    for lag in lags:
        target_date = current_date - timedelta(days=lag)
        
        val = history.loc[history['Date'] == target_date, 'New_cases'].values
        if len(val) > 0:
            row_feats[f'lag_{lag}'] = val[0]
        else:
            row_feats[f'lag_{lag}'] = 0 
            
    # Create DataFrame for prediction
    row_df = pd.DataFrame([row_feats])
    row_X = row_df[selected_feat]
    
    # Predict New Cases
    pred_new_case = final_model.predict(row_X)[0]
    pred_new_case = max(0, pred_new_case)
    
    # Calculate new Cumulative Confirmed
    last_confirmed = history.iloc[-1]['Confirmed']
    new_confirmed = last_confirmed + pred_new_case
    
    # Append to history
    new_row = pd.DataFrame({
        'Date': [current_date], 
        'New_cases': [pred_new_case],
        'Confirmed': [new_confirmed]
    })
    history = pd.concat([history, new_row], ignore_index=True)
    
    future_dates.append(current_date)
    predictions_new_cases.append(new_confirmed)
    
    current_date += timedelta(days=1)

# 7. Visualization
plt.figure(figsize=(12, 6))
plt.plot(global_df['Date'], global_df['Confirmed'], label='Historical (2020)')
plt.plot(future_dates, predictions_new_cases, label='Predicted (2021 - RF)', linestyle='--')
plt.xlabel('Date')
plt.ylabel('Confirmed Cases')
plt.title(f'COVID-19 Prediction 2021\nModel Evaluation (Validation): RF R2={results["Random Forest"]["R2"]:.2f} | KNN R2={results["KNN"]["R2"]:.2f}')
plt.legend()
plt.grid(True)
plt.savefig('prediction_2021_comparison.png')
print("Plot saved to prediction_2021_comparison.png")

# Save predictions to CSV
pred_df = pd.DataFrame({'Date': future_dates, 'Predicted_Confirmed': predictions_new_cases})
pred_df.to_csv('predictions_2021_final.csv', index=False)
print("Predictions saved to predictions_2021_final.csv")
