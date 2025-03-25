import numpy as np
import pandas as pd

from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
from sklearn.preprocessing import LabelEncoder

# ==========================================
# 1. K-fold Target Encoding Helper
# ==========================================
def kfold_target_encoding(df, col, target_col, n_splits=5, random_state=42):
    """
    Perform K-fold target encoding for a categorical column in df.
    Returns a Series with the encoded values (same length as df).
    """
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    oof_encoded = pd.Series(index=df.index, dtype=float)

    for train_idx, val_idx in kf.split(df):
        mean_target = df.iloc[train_idx].groupby(col)[target_col].mean()
        oof_encoded.iloc[val_idx] = df.iloc[val_idx][col].map(mean_target)

    # Fill unseen categories with global mean
    global_mean = df[target_col].mean()
    oof_encoded.fillna(global_mean, inplace=True)
    return oof_encoded


# ==========================================
# 2. Brand Extraction (Example)
# ==========================================
def extract_brand(item_id):
    """
    Example brand extraction from 'Item_Identifier'.
    Adjust to match your dataset patterns!
    E.g., 'FDW58' => brand 'W' if you see that the 3rd char is meaningful.
    """
    if len(item_id) >= 3:
        return item_id[2]
    else:
        return "Unknown"


# ==========================================
# 3. Multi-Seed Model Builders
# ==========================================
def build_xgb_model(seed):
    return XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=seed,
        n_jobs=-1
    )

def build_lgb_model(seed):
    return LGBMRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=seed,
        n_jobs=-1
    )

def build_cat_model(seed):
    return CatBoostRegressor(
        iterations=300,
        learning_rate=0.05,
        depth=6,
        random_seed=seed,
        verbose=False
    )


# ==========================================
# 4. OOF Predictions with Multi-Seeds
# ==========================================
def get_multi_seed_oof_preds(model_builder, X, y_log, seeds, n_splits=5):
    """
    Train a model with multiple seeds, generate OOF predictions, then average them.
    Returns:
      - oof_mean: array of out-of-fold predictions (averaged across seeds)
      - models_list: list of fitted models (one for each seed)
    """
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    # We'll store OOF predictions for each seed
    oof_all_seeds = []
    fitted_models = []

    for seed in seeds:
        model = model_builder(seed)
        oof_seed = np.zeros(len(X))

        for train_idx, val_idx in kf.split(X):
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y_log[train_idx], y_log[val_idx]

            model.fit(X_train, y_train)
            oof_seed[val_idx] = model.predict(X_val)

        # Retrain on full data
        model.fit(X, y_log)
        fitted_models.append(model)
        oof_all_seeds.append(oof_seed)

    # Average OOF predictions across seeds
    oof_mean = np.mean(oof_all_seeds, axis=0)
    return oof_mean, fitted_models


# ==========================================
# 5. Two-Level Stacking (Actually 3 layers)
# ==========================================
def run_bigmart_twolevel_stacking():

    # -----------------------
    # A. Load Data
    # -----------------------
    train_df = pd.read_csv("train_v9rqX0R.csv")
    test_df = pd.read_csv("test_AbJTz2l.csv")

    # Keep IDs for final submission
    test_ids = test_df[['Item_Identifier', 'Outlet_Identifier']]

    # Combine
    train_df['source'] = 'train'
    test_df['source'] = 'test'
    data = pd.concat([train_df, test_df], ignore_index=True)

    # -----------------------
    # B. Basic Cleaning
    # -----------------------
    # Missing Item_Weight -> mean
    data['Item_Weight'].fillna(data['Item_Weight'].mean(), inplace=True)

    # Zero visibility -> median of non-zero
    visibility_median = data.loc[data['Item_Visibility']>0, 'Item_Visibility'].median()
    data['Item_Visibility'] = data['Item_Visibility'].replace(0, visibility_median)

    # Missing Outlet_Size -> mode
    data['Outlet_Size'].fillna(data['Outlet_Size'].mode()[0], inplace=True)

    # Normalize Fat Content
    data['Item_Fat_Content'] = data['Item_Fat_Content'].replace({
        'LF': 'Low Fat',
        'low fat': 'Low Fat',
        'reg': 'Regular'
    })

    # -----------------------
    # C. Feature Engineering
    # -----------------------
    data['Outlet_Years'] = 2025 - data['Outlet_Establishment_Year']

    # Broad categories from Item_Identifier
    data['Item_Type_Combined'] = data['Item_Identifier'].apply(lambda x: x[:2])
    data['Item_Type_Combined'] = data['Item_Type_Combined'].map({
        'FD': 'Food', 'NC': 'Non-Consumable', 'DR': 'Drinks'
    })

    # Non-consumable => Fat Content = 'Non-Edible'
    data.loc[data['Item_Type_Combined']=='Non-Consumable','Item_Fat_Content'] = 'Non-Edible'

    # Brand extraction example
    data['Brand'] = data['Item_Identifier'].apply(extract_brand)

    # Outlier capping at 99th percentile (only for train)
    train_mask = (data['source']=='train')
    sales_99 = data.loc[train_mask, 'Item_Outlet_Sales'].quantile(0.99)
    data.loc[train_mask, 'Item_Outlet_Sales'] = np.where(
        data.loc[train_mask, 'Item_Outlet_Sales']>sales_99,
        sales_99,
        data.loc[train_mask, 'Item_Outlet_Sales']
    )

    # -----------------------
    # D. Target Encoding
    # -----------------------
    train_data = data[data['source']=='train'].copy()
    test_data  = data[data['source']=='test'].copy()

    # 1) Item_Type
    train_data['Item_Type_TE'] = kfold_target_encoding(
        train_data, 'Item_Type', 'Item_Outlet_Sales'
    )
    item_type_means = train_data.groupby('Item_Type')['Item_Outlet_Sales'].mean()
    test_data['Item_Type_TE'] = test_data['Item_Type'].map(item_type_means)
    global_mean = train_data['Item_Outlet_Sales'].mean()
    test_data['Item_Type_TE'].fillna(global_mean, inplace=True)

    # 2) Brand
    train_data['Brand_TE'] = kfold_target_encoding(
        train_data, 'Brand', 'Item_Outlet_Sales'
    )
    brand_means = train_data.groupby('Brand')['Item_Outlet_Sales'].mean()
    test_data['Brand_TE'] = test_data['Brand'].map(brand_means)
    test_data['Brand_TE'].fillna(global_mean, inplace=True)

    # Merge back
    data = pd.concat([train_data, test_data], ignore_index=True)

    # -----------------------
    # E. Encoding, One-Hot
    # -----------------------
    le_cols = ['Item_Fat_Content','Outlet_Size','Outlet_Location_Type','Outlet_Type','Item_Type_Combined','Brand']
    le = LabelEncoder()
    for col in le_cols:
        data[col] = le.fit_transform(data[col])

    # One-hot for Outlet_Identifier
    data = pd.get_dummies(data, columns=['Outlet_Identifier'], drop_first=True)

    # Drop original Item_Type
    data.drop(['Item_Type'], axis=1, inplace=True)

    # Example interaction
    data['MRP_OutletSize'] = data['Item_MRP'] * data['Outlet_Size']

    # -----------------------
    # F. Finalize Datasets
    # -----------------------
    data.drop(['Item_Identifier','Outlet_Establishment_Year','source'], axis=1, inplace=True)
    train_final = data.loc[:train_df.index[-1], :]
    test_final  = data.loc[train_df.index[-1]+1:, :]

    y = train_final['Item_Outlet_Sales'].values
    X = train_final.drop('Item_Outlet_Sales', axis=1)
    X_test = test_final.drop('Item_Outlet_Sales', axis=1)

    # Log-transform target
    y_log = np.log1p(y)

    # Convert X to DataFrame if needed
    if not isinstance(X, pd.DataFrame):
        X = pd.DataFrame(X)
    if not isinstance(X_test, pd.DataFrame):
        X_test = pd.DataFrame(X_test)

    # Seeds for multi-seed approach
    seeds_list = [42, 2023, 999]

    # -----------------------
    # G. Level-1: Base Models
    # -----------------------
    # 1) XGB
    xgb_oof, xgb_models = get_multi_seed_oof_preds(build_xgb_model, X, y_log, seeds_list)
    # 2) LGB
    lgb_oof, lgb_models = get_multi_seed_oof_preds(build_lgb_model, X, y_log, seeds_list)
    # 3) CatBoost
    cat_oof, cat_models = get_multi_seed_oof_preds(build_cat_model, X, y_log, seeds_list)

    # Combine OOF predictions for Level-1
    level1_oof = pd.DataFrame({
        'xgb': xgb_oof,
        'lgb': lgb_oof,
        'cat': cat_oof
    })

    # -----------------------
    # H. Level-2: First Meta-Model
    # -----------------------
    # We'll use a Ridge or XGB as the first meta-model
    meta1_model = Ridge(alpha=1.0, random_state=42)

    # OOF for meta1
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    meta1_oof_preds = np.zeros(len(X))

    for train_idx, val_idx in kf.split(level1_oof):
        X_train, X_val = level1_oof.iloc[train_idx], level1_oof.iloc[val_idx]
        y_train, y_val = y_log[train_idx], y_log[val_idx]

        meta1_model.fit(X_train, y_train)
        meta1_oof_preds[val_idx] = meta1_model.predict(X_val)

    # Retrain meta1_model on full level1_oof
    meta1_model.fit(level1_oof, y_log)

    # Evaluate OOF performance for Level-2
    meta1_oof_exp = np.expm1(meta1_oof_preds)
    y_exp = np.expm1(y_log)
    rmse_level2 = np.sqrt(mean_squared_error(y_exp, meta1_oof_exp))
    print("Level-2 (meta1) OOF RMSE:", rmse_level2)

    # -----------------------
    # I. Level-3: Second Meta-Model
    # -----------------------
    # Now we create another set of features that includes:
    #  - The base model OOF predictions (xgb_oof, lgb_oof, cat_oof)
    #  - The first meta-model's OOF predictions (meta1_oof_preds)
    # So our second meta-model sees both sets of predictions.
    level2_oof = pd.DataFrame({
        'xgb': xgb_oof,
        'lgb': lgb_oof,
        'cat': cat_oof,
        'meta1': meta1_oof_preds
    })

    meta2_model = XGBRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=3,
        random_state=42,
        n_jobs=-1
    )

    meta2_oof_preds = np.zeros(len(X))

    for train_idx, val_idx in kf.split(level2_oof):
        X_train, X_val = level2_oof.iloc[train_idx], level2_oof.iloc[val_idx]
        y_train, y_val = y_log[train_idx], y_log[val_idx]

        meta2_model.fit(X_train, y_train)
        meta2_oof_preds[val_idx] = meta2_model.predict(X_val)

    # Retrain on full
    meta2_model.fit(level2_oof, y_log)

    meta2_oof_exp = np.expm1(meta2_oof_preds)
    rmse_level3 = np.sqrt(mean_squared_error(y_exp, meta2_oof_exp))
    print("Level-3 (meta2) OOF RMSE:", rmse_level3)

    # -----------------------
    # J. Inference on Test Set
    # -----------------------
    # 1) Base model predictions on X_test (multi-seed average)
    def predict_multi_seed(models_list, X_data):
        preds_all = []
        for m in models_list:
            preds_all.append(m.predict(X_data))
        return np.mean(preds_all, axis=0)

    xgb_test_preds = predict_multi_seed(xgb_models, X_test)
    lgb_test_preds = predict_multi_seed(lgb_models, X_test)
    cat_test_preds = predict_multi_seed(cat_models, X_test)

    # 2) Level-1 test DataFrame
    level1_test = pd.DataFrame({
        'xgb': xgb_test_preds,
        'lgb': lgb_test_preds,
        'cat': cat_test_preds
    })

    # 3) First Meta-Model (Level-2) predictions on test
    meta1_test_preds = meta1_model.predict(level1_test)

    # 4) Combine for second meta-model
    level2_test = pd.DataFrame({
        'xgb': xgb_test_preds,
        'lgb': lgb_test_preds,
        'cat': cat_test_preds,
        'meta1': meta1_test_preds
    })

    # 5) Final predictions from Level-3
    meta2_test_preds = meta2_model.predict(level2_test)
    final_preds = np.expm1(meta2_test_preds)  # revert log transform

    # -----------------------
    # K. Submission
    # -----------------------
    submission = pd.DataFrame({
        'Item_Identifier': test_ids['Item_Identifier'],
        'Outlet_Identifier': test_ids['Outlet_Identifier'],
        'Item_Outlet_Sales': final_preds
    })
    submission.to_csv("twolevel_bigmart_submission.csv", index=False)
    print("Submission saved: 'twolevel_bigmart_submission.csv'")

    print("\n===== FINAL OOF RMSE (Level-3) =====")
    print(f"RMSE: {rmse_level3:.4f} (lower is better)")

# ==========================================
# 6. Run Script
# ==========================================
if __name__ == "__main__":
    run_bigmart_twolevel_stacking()
