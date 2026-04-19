import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error
import pickle
import os
import json

CURRENT_YEAR = 2024
DATA_PATH    = 'data/car_data.csv'
MODEL_PATH   = 'models/car_price_model.pkl'
ENC_PATH     = 'models/encoders.pkl'
META_PATH    = 'models/model_meta.json'
IMG_DIR      = 'static/images'

os.makedirs('models', exist_ok=True)
os.makedirs(IMG_DIR,  exist_ok=True)

# ── Load & Clean ──────────────────────────────────────────────────────────────
print("Loading data...")
df = pd.read_csv(DATA_PATH)
df.drop_duplicates(inplace=True)
df['Mileage']  = df['Mileage'].fillna(df['Mileage'].median())
df['Location'] = df['Location'].fillna(df['Location'].mode()[0])
df = df.dropna()
print(f"Clean shape: {df.shape}")

# ── Feature Engineering ───────────────────────────────────────────────────────
df['Car_Age']         = CURRENT_YEAR - df['Year']
df['Mileage_Per_Year'] = (df['Mileage'] / df['Car_Age'].replace(0, 1)).round(0)
df['Is_Luxury']       = df['Brand'].isin(['BMW', 'Mercedes-Benz', 'Audi']).astype(int)
df['Is_Electric']     = (df['Fuel_Type'] == 'Electric').astype(int)

# ── EDA Charts ────────────────────────────────────────────────────────────────
print("Generating EDA charts...")
BG = '#0d1117'

def dark_fig(w=10, h=5):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_facecolor(BG); fig.patch.set_facecolor(BG)
    return fig, ax

def dark_spines(ax):
    ax.tick_params(colors='#888888')
    for s in ax.spines.values(): s.set_edgecolor('#333333')

# 1 — Price distribution
fig, ax = dark_fig()
vals = df['Selling_Price'] / 100000
sns.histplot(vals, bins=45, kde=True, color='#e94560', ax=ax)
ax.set_title('Distribution of Car Selling Prices', color='white', fontsize=14, fontweight='bold', pad=12)
ax.set_xlabel('Selling Price (₹ Lakhs)', color='#aaaaaa', fontsize=11)
ax.set_ylabel('Count', color='#aaaaaa', fontsize=11)
dark_spines(ax)
plt.tight_layout()
plt.savefig(f'{IMG_DIR}/price_distribution.png', dpi=100, bbox_inches='tight', facecolor=BG)
plt.close()

# 2 — Price vs Year
fig, ax = dark_fig()
yr_avg = df.groupby('Year')['Selling_Price'].median() / 100000
ax.plot(yr_avg.index, yr_avg.values, color='#4cc9f0', linewidth=2.5, marker='o', markersize=5)
ax.fill_between(yr_avg.index, yr_avg.values, alpha=0.15, color='#4cc9f0')
ax.set_title('Median Resale Price by Manufacturing Year', color='white', fontsize=14, fontweight='bold', pad=12)
ax.set_xlabel('Year', color='#aaaaaa', fontsize=11)
ax.set_ylabel('Median Price (₹ Lakhs)', color='#aaaaaa', fontsize=11)
dark_spines(ax)
plt.tight_layout()
plt.savefig(f'{IMG_DIR}/price_vs_year.png', dpi=100, bbox_inches='tight', facecolor=BG)
plt.close()

# 3 — Price vs Mileage
fig, ax = dark_fig()
sample = df.sample(min(600, len(df)), random_state=42)
sc = ax.scatter(sample['Mileage'], sample['Selling_Price']/100000,
                c=sample['Car_Age'], cmap='plasma', alpha=0.65, s=22)
cbar = plt.colorbar(sc, ax=ax)
cbar.set_label('Car Age (yrs)', color='#aaaaaa')
cbar.ax.yaxis.set_tick_params(color='#888888')
plt.setp(cbar.ax.yaxis.get_ticklabels(), color='#888888')
ax.set_title('Selling Price vs Mileage (coloured by Car Age)', color='white', fontsize=14, fontweight='bold', pad=12)
ax.set_xlabel('Mileage (km)', color='#aaaaaa', fontsize=11)
ax.set_ylabel('Selling Price (₹ Lakhs)', color='#aaaaaa', fontsize=11)
dark_spines(ax)
plt.tight_layout()
plt.savefig(f'{IMG_DIR}/price_vs_mileage.png', dpi=100, bbox_inches='tight', facecolor=BG)
plt.close()

# 4 — Avg price by brand
fig, ax = dark_fig(11, 6)
brand_avg = df.groupby('Brand')['Selling_Price'].mean().sort_values() / 100000
colors = ['#e94560' if b in ['BMW','Mercedes-Benz','Audi'] else '#4cc9f0' for b in brand_avg.index]
brand_avg.plot(kind='barh', ax=ax, color=colors, edgecolor='none')
ax.set_title('Average Resale Price by Brand (₹ Lakhs)', color='white', fontsize=14, fontweight='bold', pad=12)
ax.set_xlabel('Average Price (₹ Lakhs)', color='#aaaaaa', fontsize=11)
ax.set_ylabel('')
dark_spines(ax)
plt.tight_layout()
plt.savefig(f'{IMG_DIR}/price_by_brand.png', dpi=100, bbox_inches='tight', facecolor=BG)
plt.close()

# 5 — Top cities avg price
fig, ax = dark_fig(11, 5)
city_avg = df.groupby('Location')['Selling_Price'].mean().sort_values(ascending=False).head(15) / 100000
city_avg.plot(kind='bar', ax=ax, color='#f0a500', edgecolor='none')
ax.set_title('Average Resale Price by City — Top 15 (₹ Lakhs)', color='white', fontsize=14, fontweight='bold', pad=12)
ax.set_xlabel('', color='#aaaaaa')
ax.set_ylabel('Avg Price (₹ Lakhs)', color='#aaaaaa', fontsize=11)
ax.tick_params(axis='x', rotation=45)
dark_spines(ax)
plt.tight_layout()
plt.savefig(f'{IMG_DIR}/price_by_city.png', dpi=100, bbox_inches='tight', facecolor=BG)
plt.close()

print("Charts saved.")

# ── Encoding ──────────────────────────────────────────────────────────────────
cat_cols = ['Brand', 'Model', 'Fuel_Type', 'Transmission', 'Location']
encoders = {}
df_enc   = df.copy()
for col in cat_cols:
    le = LabelEncoder()
    df_enc[col] = le.fit_transform(df_enc[col].astype(str))
    encoders[col] = le

options = {col: sorted(df[col].dropna().unique().tolist()) for col in cat_cols}

# ── Train / Test ──────────────────────────────────────────────────────────────
features = ['Brand','Model','Year','Car_Age','Mileage','Mileage_Per_Year',
            'Fuel_Type','Transmission','Location','Is_Luxury','Is_Electric']

X = df_enc[features]
y = df_enc['Selling_Price']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ── Models ────────────────────────────────────────────────────────────────────
print("\nTraining models...")
lr = LinearRegression()
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)
lr_r2  = r2_score(y_test, lr_pred)
lr_mse = mean_squared_error(y_test, lr_pred)
print(f"Linear Regression  → R²: {lr_r2:.4f} | RMSE: ₹{np.sqrt(lr_mse):,.0f}")

rf = RandomForestRegressor(n_estimators=250, max_depth=14, min_samples_leaf=3, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
rf_r2  = r2_score(y_test, rf_pred)
rf_mse = mean_squared_error(y_test, rf_pred)
print(f"Random Forest      → R²: {rf_r2:.4f} | RMSE: ₹{np.sqrt(rf_mse):,.0f}")

# Feature importance
fig, ax = dark_fig(10, 5)
imp = pd.Series(rf.feature_importances_, index=features).sort_values()
imp.plot(kind='barh', ax=ax, color='#4cc9f0', edgecolor='none')
ax.set_title('Feature Importance — Random Forest', color='white', fontsize=14, fontweight='bold', pad=12)
ax.set_xlabel('Importance', color='#aaaaaa', fontsize=11)
dark_spines(ax)
plt.tight_layout()
plt.savefig(f'{IMG_DIR}/feature_importance.png', dpi=100, bbox_inches='tight', facecolor=BG)
plt.close()

# ── Save ─────────────────────────────────────────────────────────────────────
with open(MODEL_PATH, 'wb') as f: pickle.dump(rf, f)
with open(ENC_PATH,   'wb') as f: pickle.dump(encoders, f)

meta = {
    'features': features,
    'options':  options,
    'metrics': {
        'rf_r2':   round(rf_r2, 4),
        'rf_rmse': round(float(np.sqrt(rf_mse)), 2),
        'lr_r2':   round(lr_r2, 4),
        'lr_rmse': round(float(np.sqrt(lr_mse)), 2),
    },
    'current_year': CURRENT_YEAR
}
with open(META_PATH, 'w') as f: json.dump(meta, f, indent=2)

print(f"\n✅ All artifacts saved.")
print(f"Best Model: Random Forest | R²={rf_r2:.4f} | RMSE=₹{np.sqrt(rf_mse):,.0f}")
