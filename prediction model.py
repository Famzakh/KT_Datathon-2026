import os
import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
import warnings
warnings.filterwarnings('ignore')

# Import callback for XGBoost early stopping (Note: currently not used for XGBoost itself)
# Removed 'from xgboost.callback import EarlyStopping' as it was causing conflict
from lightgbm.callback import early_stopping # Correct import for LightGBM early stopping

path = '/content/drive/MyDrive/Data/' # Sửa lại nếu chạy trên Kaggle (/kaggle/input/...)
files_in_dir = os.listdir(path)

sales_file = next((f for f in files_in_dir if 'sales.csv' in f), None)
promo_file = next((f for f in files_in_dir if 'promotions.csv' in f), None)

print("Đang nạp dữ liệu...")
sales = pd.read_csv(os.path.join(path, sales_file), parse_dates=['Date'])
sales.sort_values('Date', inplace=True)

# ------ Phase 2: Build Base Framework & Time Features ------
future_dates = pd.date_range(start='2023-01-01', end='2024-07-01')
test_df = pd.DataFrame({'Date': future_dates})

full_df = pd.concat([sales[['Date', 'Revenue', 'COGS']], test_df], ignore_index=True)
full_df.sort_values('Date', inplace=True)
full_df.reset_index(drop=True, inplace=True)

full_df['dayofweek'] = full_df['Date'].dt.dayofweek
full_df['month'] = full_df['Date'].dt.month
full_df['day'] = full_df['Date'].dt.day
full_df['dayofyear'] = full_df['Date'].dt.dayofyear
full_df['quarter'] = full_df['Date'].dt.quarter
full_df['is_weekend'] = full_df['dayofweek'].isin([5, 6]).astype(int)
full_df['sin_doy'] = np.sin(2 * np.pi * full_df['dayofyear'] / 365.25)
full_df['cos_doy'] = np.cos(2 * np.pi * full_df['dayofyear'] / 365.25)

full_df['is_double_day'] = (full_df['day'] == full_df['month']).astype(int)
full_df['is_payday'] = full_df['day'].isin([1, 2, 3, 4, 5, 25, 26, 27, 28, 29, 30, 31]).astype(int)
full_df['is_black_friday'] = ((full_df['month'] == 11) & (full_df['dayofweek'] == 4) & (full_df['day'] >= 23) & (full_df['day'] <= 29)).astype(int)

tet_dates = pd.to_datetime(['2012-01-23', '2013-02-10', '2014-01-31', '2015-02-19', '2016-02-08', '2017-01-28', '2018-02-16', '2019-02-05', '2020-01-25', '2021-02-12', '2022-02-01', '2023-01-22', '2024-02-10'])
gio_to_dates = pd.to_datetime(['2012-03-31', '2013-04-19', '2014-04-09', '2015-04-28', '2016-04-16', '2017-04-06', '2018-04-25', '2019-04-14', '2020-04-02', '2021-04-21', '2022-04-10', '2023-04-29', '2024-04-18'])
trung_thu_dates = pd.to_datetime(['2012-09-30', '2013-09-19', '2014-09-08', '2015-09-27', '2016-09-15', '2017-10-04', '2018-09-24', '2019-09-13', '2020-10-01', '2021-09-21', '2022-09-10', '2023-09-29', '2024-09-17'])

full_df['is_tet'] = full_df['Date'].isin(tet_dates).astype(int)
full_df['is_gio_to'] = full_df['Date'].isin(gio_to_dates).astype(int)
full_df['is_trung_thu'] = full_df['Date'].isin(trung_thu_dates).astype(int)

full_df['days_to_tet'] = 0
for tet in tet_dates:
    mask = (full_df['Date'] < tet) & (full_df['Date'] >= tet - pd.Timedelta(days=21))
    full_df.loc[mask, 'days_to_tet'] = (tet - full_df.loc[mask, 'Date']).dt.days

# ------ Phase 3: High-Impact Features (Promos & Vectorized Lags) ------
active_promos, max_discount, has_stackable = [], [], []

if promo_file:
    promos = pd.read_csv(os.path.join(path, promo_file), parse_dates=['start_date', 'end_date'])
    for d in full_df['Date']:
        active = promos[(promos['start_date'] <= d) & (promos['end_date'] >= d)]
        active_promos.append(active.shape[0])
        max_discount.append(active['discount_value'].max() if not active.empty else 0)
        has_stackable.append(active['stackable_flag'].max() if not active.empty and 'stackable_flag' in active else 0)
else:
    active_promos = max_discount = has_stackable = [0] * len(full_df)

full_df['active_promos'] = active_promos
full_df['max_discount'] = max_discount
full_df['has_stackable'] = has_stackable

full_df['lag_7_rev'] = full_df['Revenue'].shift(7)
full_df['lag_28_rev'] = full_df['Revenue'].shift(28)
full_df['lag_364_rev'] = full_df['Revenue'].shift(364)

# Thêm Moving Average 4, 7, 14 cho Revenue
full_df['roll_4_rev'] = full_df['Revenue'].shift(1).rolling(4).mean()
full_df['roll_7_rev'] = full_df['Revenue'].shift(1).rolling(7).mean()
full_df['roll_14_rev'] = full_df['Revenue'].shift(1).rolling(14).mean()

full_df['lag_7_cogs'] = full_df['COGS'].shift(7)
full_df['lag_28_cogs'] = full_df['COGS'].shift(28)
full_df['lag_364_cogs'] = full_df['COGS'].shift(364)

# Thêm Moving Average 4, 7, 14 cho COGS
full_df['roll_4_cogs'] = full_df['COGS'].shift(1).rolling(4).mean()
full_df['roll_7_cogs'] = full_df['COGS'].shift(1).rolling(7).mean()
full_df['roll_14_cogs'] = full_df['COGS'].shift(1).rolling(14).mean()

base_feats = ['dayofweek', 'month', 'day', 'dayofyear', 'quarter', 'is_weekend', 'sin_doy', 'cos_doy',
              'is_double_day', 'is_payday', 'is_black_friday', 'is_tet', 'is_gio_to', 'is_trung_thu', 'days_to_tet',
              'active_promos', 'max_discount', 'has_stackable']

# Cập nhật danh sách features
features_rev = base_feats + ['lag_7_rev', 'lag_28_rev', 'lag_364_rev', 'roll_4_rev', 'roll_7_rev', 'roll_14_rev']
features_cogs = base_feats + ['lag_7_cogs', 'lag_28_cogs', 'lag_364_cogs', 'roll_4_cogs', 'roll_7_cogs', 'roll_14_cogs']

# ------ Phase 4: TimeSeriesSplit & Early Stopping Setup ------
from sklearn.metrics import mean_squared_error # Nhớ thêm cái này ở đầu file cùng dòng với mean_absolute_error

train_full = full_df[(full_df['Date'] < '2023-01-01')].dropna().reset_index(drop=True)
X_train_rev_all, y_train_rev_all = train_full[features_rev], train_full['Revenue']
X_train_cogs_all, y_train_cogs_all = train_full[features_cogs], train_full['COGS']

tscv = TimeSeriesSplit(n_splits=3) # Sử dụng 3-Fold CV chặt chẽ theo thời gian

# Cấu hình Custom Loss để ép model tối ưu thẳng vào chỉ số MAE
xgb_params = {'n_estimators': 3000, 'learning_rate': 0.03, 'max_depth': 6, 'objective': 'reg:absoluteerror', 'n_jobs': -1, 'random_state': 42}
lgb_params = {'n_estimators': 3000, 'learning_rate': 0.03, 'max_depth': 6, 'objective': 'mae', 'n_jobs': -1, 'random_state': 42, 'verbose': -1}
cat_params = {'iterations': 3000, 'learning_rate': 0.03, 'depth': 6, 'loss_function': 'MAE', 'random_seed': 42, 'verbose': 0}

xgb_best_iters_rev, lgb_best_iters_rev, cat_best_iters_rev = [], [], []

cv_mae, cv_rmse, cv_r2 = [], [], []

print("\n🚀 Đang chạy TimeSeriesSplit CV & Đánh giá Model...")
fold = 1
for train_index, val_index in tscv.split(X_train_rev_all):
    X_tr, X_va = X_train_rev_all.iloc[train_index], X_train_rev_all.iloc[val_index]
    y_tr, y_va = y_train_rev_all.iloc[train_index], y_train_rev_all.iloc[val_index]

    # Train Revenue
    x_rev = XGBRegressor(**xgb_params, early_stopping_rounds=100)
    x_rev.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    xgb_best_iters_rev.append(x_rev.best_iteration)

    l_rev = LGBMRegressor(**lgb_params)
    l_rev.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], callbacks=[early_stopping(100, verbose=False)])
    lgb_best_iters_rev.append(l_rev.best_iteration_)

    c_rev = CatBoostRegressor(**cat_params)
    c_rev.fit(X_tr, y_tr, eval_set=(X_va, y_va), early_stopping_rounds=100)
    cat_best_iters_rev.append(c_rev.get_best_iteration())

    # --- ĐÁNH GIÁ (EVALUATION) TRÊN TẬP VALIDATION ---
    pred_xgb = x_rev.predict(X_va)
    pred_lgb = l_rev.predict(X_va)
    pred_cat = c_rev.predict(X_va)

    # Dùng đúng tỷ lệ ensemble hiện tại của bạn (0.4 / 0.4 / 0.2)
    ensemble_pred = 0.4 * pred_xgb + 0.4 * pred_lgb + 0.2 * pred_cat

    fold_mae = mean_absolute_error(y_va, ensemble_pred)
    fold_rmse = np.sqrt(mean_squared_error(y_va, ensemble_pred))
    fold_r2 = r2_score(y_va, ensemble_pred)

    cv_mae.append(fold_mae)
    cv_rmse.append(fold_rmse)
    cv_r2.append(fold_r2)

    print(f"Fold {fold} | MAE: {fold_mae:.2f} | RMSE: {fold_rmse:.2f} | R²: {fold_r2:.4f}")
    fold += 1

print("-" * 50)
print(f"📊 KẾT QUẢ CV TRUNG BÌNH:")
print(f"Mean MAE:  {np.mean(cv_mae):.2f}")
print(f"Mean RMSE: {np.mean(cv_rmse):.2f}")
print(f"Mean R²:   {np.mean(cv_r2):.4f}")
print("-" * 50)

# ------ Phase 5: Train Final Meta-Ensemble trên 100% Data ------
# Huấn luyện mô hình cuối cùng trên toàn bộ dữ liệu với số vòng lặp tối ưu
print(f"🔥 Huấn luyện Final Models với n_estimators động...")
opt_xgb_iter = int(np.mean(xgb_best_iters_rev) * 1.1) # Boost nhẹ 10% do có nhiều data hơn
opt_lgb_iter = int(np.mean(lgb_best_iters_rev) * 1.1)
opt_cat_iter = int(np.mean(cat_best_iters_rev) * 1.1)

xgb_rev_final = XGBRegressor(**{**xgb_params, 'n_estimators': opt_xgb_iter}).fit(X_train_rev_all, y_train_rev_all)
lgb_rev_final = LGBMRegressor(**{**lgb_params, 'n_estimators': opt_lgb_iter}).fit(X_train_rev_all, y_train_rev_all)
cat_rev_final = CatBoostRegressor(**{**cat_params, 'iterations': opt_cat_iter}).fit(X_train_rev_all, y_train_rev_all)

xgb_cogs_final = XGBRegressor(**{**xgb_params, 'n_estimators': opt_xgb_iter}).fit(X_train_cogs_all, y_train_cogs_all)
lgb_cogs_final = LGBMRegressor(**{**lgb_params, 'n_estimators': opt_lgb_iter}).fit(X_train_cogs_all, y_train_cogs_all)
cat_cogs_final = CatBoostRegressor(**{**cat_params, 'iterations': opt_cat_iter}).fit(X_train_cogs_all, y_train_cogs_all)

# --- Feature Importance Logging (Dùng cho Báo cáo Report) ---
feature_importance_df = pd.DataFrame({
    'Feature': features_rev,
    'Importance': xgb_rev_final.feature_importances_
}).sort_values(by='Importance', ascending=False)
print("\n🏆 Top 10 Features Quan Trọng Nhất (Lấy vào báo cáo):")
print(feature_importance_df.head(10).to_string(index=False))

# ------ Phase 6: Recursive Inference An Toàn (Cho tập Test) ------
print("\n🚀 Đang chạy dự báo đệ quy cho tập Test (2023 - 2024)...")
test_start_idx = full_df[full_df['Date'] == '2023-01-01'].index[0]

for i in range(test_start_idx, len(full_df)):
    full_df.loc[i, 'lag_7_rev'] = full_df.loc[i-7, 'Revenue']
    full_df.loc[i, 'lag_28_rev'] = full_df.loc[i-28, 'Revenue']
    full_df.loc[i, 'lag_364_rev'] = full_df.loc[i-364, 'Revenue']

    # Cập nhật đệ quy cho cả 3 Rolling Windows
    full_df.loc[i, 'roll_4_rev'] = full_df.loc[i-4:i-1, 'Revenue'].mean()
    full_df.loc[i, 'roll_7_rev'] = full_df.loc[i-7:i-1, 'Revenue'].mean()
    full_df.loc[i, 'roll_14_rev'] = full_df.loc[i-14:i-1, 'Revenue'].mean()

    full_df.loc[i, 'lag_7_cogs'] = full_df.loc[i-7, 'COGS']
    full_df.loc[i, 'lag_28_cogs'] = full_df.loc[i-28, 'COGS']
    full_df.loc[i, 'lag_364_cogs'] = full_df.loc[i-364, 'COGS']

    # Cập nhật đệ quy cho cả 3 Rolling Windows
    full_df.loc[i, 'roll_4_cogs'] = full_df.loc[i-4:i-1, 'COGS'].mean()
    full_df.loc[i, 'roll_7_cogs'] = full_df.loc[i-7:i-1, 'COGS'].mean()
    full_df.loc[i, 'roll_14_cogs'] = full_df.loc[i-14:i-1, 'COGS'].mean()

    X_pred_rev = full_df.loc[[i], features_rev]
    X_pred_cogs = full_df.loc[[i], features_cogs]

    rev_pred = 0.4 * xgb_rev_final.predict(X_pred_rev)[0] + 0.4 * lgb_rev_final.predict(X_pred_rev)[0] + 0.2 * cat_rev_final.predict(X_pred_rev)[0]
    cogs_pred = 0.4 * xgb_cogs_final.predict(X_pred_cogs)[0] + 0.4 * lgb_cogs_final.predict(X_pred_cogs)[0] + 0.2 * cat_cogs_final.predict(X_pred_cogs)[0]

    full_df.loc[i, 'Revenue'] = rev_pred
    full_df.loc[i, 'COGS'] = cogs_pred

# ------ Phase 7: Xuất file Submission ------
submission = full_df[full_df['Date'] >= '2023-01-01'][['Date', 'Revenue', 'COGS']]
submission['Date'] = submission['Date'].dt.strftime('%Y-%m-%d')
submission.to_csv('submission.csv', index=False)

print("\n✅ XONG! File 'submission.csv' đã sẵn sàng. Chạy đoạn code này và nộp lên Kaggle ngay nhé!")