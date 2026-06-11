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
from sklearn.model_selection import KFold, TimeSeriesSplit
import datetime
from sklearn.metrics import mean_squared_error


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

test_ids = test['Place_ID X Date'] # Guardamos ID para la entrega
X_test = test.drop(['Place_ID X Date', 'Date', 'Place_ID'], axis=1, errors='ignore')

# Alineamos las columnas: X_test solo debe tener las columnas que existen en X
X_test = X_test[X.columns]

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
for col in X.columns:
    median_value = X[col].median()
    X[col].fillna(median_value, inplace=True)
    X_test[col].fillna(median_value, inplace=True)
print("Valores faltantes imputados.")

# %%
## Experimento 2: transformación logarítmica del target
y_original = y.astype(float).copy()

# Toggle: prueba con y sin log
USE_LOG_TARGET = True  

if USE_LOG_TARGET:
    y_model = np.log1p(y_original)     # target para entrenar
else:
    y_model = y_original               # target sin transformar  # log(1 + y) para manejar posibles ceros

# %% [markdown]
# ## XGBoost

# %%
# Aplicamos XGBoost para modelar la calidad del aire (PM2.5)
xgb_model = xgb.XGBRegressor(
    n_estimators=1500,          
    learning_rate=0.04,
    max_depth=6,
    subsample=0.85,
    colsample_bytree=0.85,
    random_state=12345,
    n_jobs=-1,
    tree_method="hist"
)

tscv = TimeSeriesSplit(n_splits=5)

rmses = []
for fold, (tr, va) in enumerate(tscv.split(X.iloc[order]), 1):
    tr_idx = order[tr]
    va_idx = order[va]

    X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
    y_tr = y_model.iloc[tr_idx]                 # para entrenar (log o no log)
    y_va_original = y_original.iloc[va_idx]     # para evaluar (siempre original)

    # Early stopping necesita eval_set
    xgb_model.fit(
        X_tr, y_tr,
        eval_set=[(X_va, y_model.iloc[va_idx])],
        verbose=False
    )


    pred_va_model = xgb_model.predict(X_va)     # en espacio del modelo (log o no log)

    # Volver a escala original si entrenaste con log
    if USE_LOG_TARGET:
        pred_va = np.expm1(pred_va_model)
    else:
        pred_va = pred_va_model

    rmse = np.sqrt(mean_squared_error(y_va_original, pred_va))
    rmses.append(rmse)
    print(f"Fold {fold} RMSE XGB (original): {rmse:.4f}")

score_xgb = np.array(rmses)
print(f"\nRMSE Promedio XGB (original): {score_xgb.mean():.4f}")
print(f"Desviación (+/-): {score_xgb.std():.4f}")

# %%
print(f"XGBoost RMSE:  {score_xgb.mean():.4f}")

# %%
# Re-entrenamiento con TODOS los datos (Train completo)
print("Entrenando XGBoost con el 100% de los datos para la entrega...")
xgb_model.fit(X, y_model)  # entrenar en el espacio del modelo (log o no log)

# Predicción y Guardado
print("Generando predicciones sobre el Test...")
pred_test_model = xgb_model.predict(X_test)

# Volver a escala original si entrenaste con log
if USE_LOG_TARGET:
    final_preds = np.expm1(pred_test_model)
else:
    final_preds = pred_test_model

final_preds = np.clip(final_preds, 0, None)
print("Predicciones generadas.")
print(final_preds.mean())

# %%
timestamp = datetime.datetime.now().strftime("%d%H%M") # Día, Hora, Minuto
filename = f"Sub_XGBoost_RMSE{score_xgb.mean():.2f}_{timestamp}.csv"

# %%
submission = pd.DataFrame({
    'Place_ID X Date': test_ids,
    'target': final_preds
})

# %%
submission.to_csv(filename, index=False)
print(f"Archivo generado-> {filename}")


