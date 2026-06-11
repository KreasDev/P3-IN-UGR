# %% [markdown]
# # Practica 3. P3-Lopez-Matamoros-Alejandro
# Autor: Alejandro López Matamoros
# 
# Fecha: 7 de enero de 2026
# 
# Contenido:
# 
# - Código necesario para la práctica 3: competición
# - Inteligencia de Negocio
# - Universidad de Granada
# 
# Archivos de datos:
# 
#     Train.csv
#     Test.csv
#     SampleSubmission.csv

# %% [markdown]
# # Librerias utilizadas

# %%
import seaborn as sns
import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
import xgboost as xgb 
import optuna
from sklearn.model_selection import TimeSeriesSplit
import datetime
from sklearn.metrics import mean_squared_error
import lightgbm as lgb
from catboost import CatBoostRegressor

# %% [markdown]
# # Lectura de archivos

# %%
train = pd.read_csv('Train.csv')
test = pd.read_csv('Test.csv')

# Guardar ID del test para la entrega (IMPORTANTE)
test_ids = test['Place_ID X Date']


# %%
train.info()

# %%
# Revisamos cuantos tipos de datos tenemos en  nuestras columnas 
train.dtypes.value_counts()

# %%
train.columns

# %% [markdown]
# ## Ingeniería de datos
# 

# %%
# convertimos fechas a características numéricas 
for df in [train, test]:
    df['Date'] = pd.to_datetime(df['Date'])
    df['month'] = df['Date'].dt.month
    df['day'] = df['Date'].dt.day
    df['dayofweek'] = df['Date'].dt.dayofweek

# %%
# Validacion temporal con TimeSeriesSplit
# Guardamos la fecha del train para poder ordenar y hacer CV por tiempo
train_dates = train['Date'].copy()

# Orden cronológico (importante para TimeSeriesSplit)
order = np.argsort(train_dates.values)

# %%
cols_to_drop = [
    'target_min', 'target_max', 'target_variance', 'target_count',
    'Place_ID X Date', 'Date', 'Place_ID', 'target'
]
existing_cols_to_drop = [c for c in cols_to_drop if c in train.columns]

X = train.drop(existing_cols_to_drop, axis=1)
y = train['target']
y_original = y.astype(float).copy()

test_ids = test['Place_ID X Date'] # Guardamos ID para la entrega
X_test = test.drop(['Place_ID X Date', 'Date', 'Place_ID'], axis=1, errors='ignore')

# Alineamos las columnas: X_test solo debe tener las columnas que existen en X
X_test = X_test.reindex(columns=X.columns)


print("Columnas en X (Train):", X.shape[1])
print("Columnas en X_test (Test):", X_test.shape[1])

assert X.shape[1] == X_test.shape[1], "¡Error! Train y Test deben tener el mismo número de columnas"
print("Train y Test alineados.")

# %% [markdown]
# # Análisis de los datos

# %% [markdown]
# ## Visualización

# %%
print("\n--- Estadísticas del Target (PM2.5) ---")
print(train['target'].describe())

# %%
sns.displot(data=train, x="target", aspect=3, kde=True) # Distribución de la variable objetivo
plt.title('Distribución de la variable objetivo')
plt.xlabel('target')

# %% [markdown]
# Podemos ver que la variable objetivo no está normalmente distribuida, sino que tiene una cola larga a la derecha. La mayor parte de los valores están concentrados cerca de cero, aproximadamente entre 0 y 50.

# %% [markdown]
# ## Correlación

# %%
# Calculamos la matriz de correlación solo con columnas numéricas, incluyendo el target
X_with_target = pd.concat([X, y], axis=1)
corr_matrix = X_with_target.corr()

# Filtramos para ver solo las variables que más se relacionan con el 'target' (positiva o negativamente)
# Obtenemos las columnas con mayor correlación absoluta con el target
target_corr = corr_matrix["target"].abs().sort_values(ascending=False)
top_corr_features = target_corr[target_corr > 0.5].index.tolist()

# Si solo hay 'target', bajamos el umbral para ver más variables
if len(top_corr_features) <= 1:
	top_corr_features = target_corr.head(21).index.tolist()  # Top 10 + target

plt.figure(figsize=(12, 10))
# Pintamos el heatmap solo con esas variables clave
sns.heatmap(X_with_target[top_corr_features].corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Top Variables Correlacionadas con la Calidad del Aire (PM2.5)')
plt.show()

print("Variables clave identificadas:", list(top_corr_features))

# %% [markdown]
# El análisis de correlación identificó como variables más relevantes los gases CO, NO2 y HCHO.

# %% [markdown]
# # Preprocesamiento de datos

# %% [markdown]
# ## Outliers

# %%
# Identificamos outliers de las variables con mayor correlación al target segun el heatmap
vars_to_plot = [col for col in top_corr_features if col != 'target']

# Visualizamos con boxplots
plt.figure(figsize=(15, 8))
# Estandarizamos los datos solo para visualizarlos en la misma escala
data_norm = (X[vars_to_plot] - X[vars_to_plot].mean()) / X[vars_to_plot].std()
sns.boxplot(data=data_norm)
plt.xticks(rotation=45)
plt.title('Detección Visual de Outliers (Datos Estandarizados)')
plt.ylabel('Desviaciones Estándar desde la Media')
plt.grid(True, alpha=0.3)
plt.show()

# Experimento 1: 
# Podemos ver que encontramos varios valores atípicos o no comunes en estas variables. No obstante,
# decidimos no eliminarlos ya que podrían representar condiciones atmosféricas reales que afectan la calidad del aire.
# Por el contrario, decidimos quedarnos con los valores y seleccionar dos algoritmos robustos a outliers para el modelado. 

# %% [markdown]
# ## Valores faltantes

# %%
## Experimento 2:Imputación de valores faltantes con la mediana
print("\n--- Valores Faltantes en el Dataset ---")
missing_train = X.isnull().sum()
missing_test = X_test.isnull().sum()
print("Valores faltantes en Train:\n", missing_train[missing_train > 0])
print("Valores faltantes en Test:\n", missing_test[missing_test > 0])
# Imputamos con la mediana
medians = X.median(numeric_only=True)
X = X.fillna(medians)
X_test = X_test.fillna(medians)


# %%
## Experimento 4: preparar dataset ordenado por fechas
X_sorted = X.iloc[order].reset_index(drop=True)
y_sorted = y_original.iloc[order].reset_index(drop=True)

tscv_optuna = TimeSeriesSplit(n_splits=5)

# %% [markdown]
# ## OPTUNA

# %%
# EXP 4: OPTUNA - función objetivo (minimizar RMSE en validación temporal)
def objective(trial):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 800, 2500),
        "max_depth": trial.suggest_int("max_depth", 3, 8),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.08),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 10.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.0, 10.0),
        "random_state": 42,
        "n_jobs": -1,
        "tree_method": "hist",
    }

    use_log = trial.suggest_categorical("use_log", [True, False])

    rmses = []
    for train_idx, val_idx in tscv_optuna.split(X_sorted):
        X_tr, X_val = X_sorted.iloc[train_idx], X_sorted.iloc[val_idx]
        y_tr, y_val = y_sorted.iloc[train_idx], y_sorted.iloc[val_idx]  # y_val siempre original

        y_tr_fit = np.log1p(y_tr) if use_log else y_tr

        model = xgb.XGBRegressor(**params)
        model.fit(X_tr, y_tr_fit, verbose=False)

        pred_val = model.predict(X_val)
        if use_log:
            pred_val = np.expm1(pred_val)

        pred_val = np.clip(pred_val, 0, None)
        rmse = np.sqrt(mean_squared_error(y_val, pred_val))
        rmses.append(rmse)

    return float(np.mean(rmses))


# %%
#print("\n--- EXP 4: Optuna - buscando hiperparámetros (20 trials) ---")
#study = optuna.create_study(direction="minimize")
#study.optimize(objective, n_trials=20)

#print("\n>>> Mejores parámetros encontrados:")
#print(study.best_params)
#print(f"Mejor RMSE temporal (original): {study.best_value:.4f}")

# Mejores parámetros encontrados (de la ejecución previa de Optuna)
best_params_optuna = {
    "n_estimators": 882,
    "max_depth": 6,
    "learning_rate": 0.020786556528482943,
    "subsample": 0.7994482958052602,
    "colsample_bytree": 0.6512690933604453,
    "min_child_weight": 1,
    "reg_alpha": 3.108688892240223,
    "reg_lambda": 5.459522145702929,
    "use_log": False
}

use_log_final = best_params_optuna["use_log"]

best_params = {
    "n_estimators": best_params_optuna["n_estimators"],
    "max_depth": best_params_optuna["max_depth"],
    "learning_rate": best_params_optuna["learning_rate"],
    "subsample": best_params_optuna["subsample"],
    "colsample_bytree": best_params_optuna["colsample_bytree"],
    "min_child_weight": best_params_optuna["min_child_weight"],
    "reg_alpha": best_params_optuna["reg_alpha"],
    "reg_lambda": best_params_optuna["reg_lambda"],
    "random_state": 42,
    "n_jobs": -1,
    "tree_method": "hist"
}

y_fit = np.log1p(y_original) if use_log_final else y_original


# %%
# ==============================================================================
# EXP 7: Ensemble heterogéneo (XGB bagging + LGBM + CatBoost) 
# ==============================================================================

# -------------------------
# 1) XGBoost Bagging
# -------------------------
seeds = [1, 7, 42, 123, 2026]   
preds_xgb = []

for s in seeds:
    params_seed = best_params.copy()
    params_seed["random_state"] = s

    model_xgb = xgb.XGBRegressor(**params_seed)
    model_xgb.fit(X, y_fit, verbose=False)

    p = model_xgb.predict(X_test)
    if use_log_final:
        p = np.expm1(p)

    p = np.clip(p, 0, None)
    preds_xgb.append(p)

pred_xgb = np.mean(preds_xgb, axis=0)
print("XGB listo. Media pred:", float(np.mean(pred_xgb)))

# -------------------------
# 2) LightGBM
# -------------------------
lgb_params = {
    "n_estimators": 2000,
    "learning_rate": 0.02,
    "num_leaves": 63,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": 42,
    "n_jobs": -1,
}

model_lgb = lgb.LGBMRegressor(**lgb_params)
model_lgb.fit(X, y_fit)

pred_lgb = model_lgb.predict(X_test)
if use_log_final:
    pred_lgb = np.expm1(pred_lgb)

pred_lgb = np.clip(pred_lgb, 0, None)
print("LGBM listo. Media pred:", float(np.mean(pred_lgb)))

# -------------------------
# 3) CatBoost
# -------------------------
cat_params = {
    "iterations": 2500,
    "learning_rate": 0.03,
    "depth": 8,
    "loss_function": "RMSE",
    "random_seed": 42,
    "verbose": 500
}

model_cat = CatBoostRegressor(**cat_params)
model_cat.fit(X, y_fit)

pred_cat = model_cat.predict(X_test)
if use_log_final:
    pred_cat = np.expm1(pred_cat)

pred_cat = np.clip(pred_cat, 0, None)
print("CAT listo. Media pred:", float(np.mean(pred_cat)))

# -------------------------
# 4) Ensemble final 
# -------------------------
# pred_final = (pred_xgb + pred_lgb + pred_cat) / 3.0

pred_final = 0.45*pred_xgb + 0.15*pred_lgb + 0.40*pred_cat # Exp 8. Pesos ajustados según desempeño individual, basado en RMSE obtenido en experimento anterior

pred_final = np.clip(pred_final, 0, None)
print("Ensemble final listo. Media pred:", float(np.mean(pred_final)))

timestamp = datetime.datetime.now().strftime("%d%H%M")
filename = f"Sub_Exp8_EnsembleWeighted_RMSE30.7969_{timestamp}.csv"

submission = pd.DataFrame({
    "Place_ID X Date": test_ids,
    "target": pred_final
})
submission.to_csv(filename, index=False)

print(f"Archivo generado -> {filename}")



