#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
============================================================================
  PROYECTO DE ML: Predicción de Precipitación Pluvial
  Región: SUR / SURESTE de México
  Autor: Data Scientist Senior
  Librerías: Pandas, Scikit-Learn, TensorFlow, Folium, Geopandas, Seaborn
============================================================================
"""

import warnings
warnings.filterwarnings('ignore')

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')           # backend no-interactivo para guardar PNGs
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    confusion_matrix, accuracy_score, f1_score, roc_auc_score,
    classification_report, ConfusionMatrixDisplay
)

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GRU, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# ─── Rutas ───────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

PATH_CLIMA   = os.path.join(BASE_DIR, 'dataset_clima.csv')
PATH_AIRE    = os.path.join(BASE_DIR, 'aire_emisiones.csv')
PATH_CONAGUA = os.path.join(BASE_DIR, 'data.csv')
PATH_KMZ     = os.path.join(BASE_DIR, 'EstacionesClimatologicas.kmz')
PATH_SAVE    = os.path.join(BASE_DIR, 'dataset_propio.csv')

# Estados de interés (Sur / Sureste)
ESTADOS_SUR = ['Chiapas', 'Oaxaca', 'Quintana_Roo', 'Tabasco', 'Campeche', 'Veracruz']

print('=' * 80)
print('  PASO 1 ─ Integración de Datasets (Creación del Dataset Propio)')
print('=' * 80)

# ══════════════════════════════════════════════════════════════════════════
# 1-A  Cargar dataset diario de clima (base)
# ══════════════════════════════════════════════════════════════════════════
df_clima = pd.read_csv(PATH_CLIMA, parse_dates=['Fecha'])
print(f'\n✓ Clima Sur cargado: {df_clima.shape}')
print(f'  Estados encontrados: {df_clima["Estado"].unique().tolist()}')

# Mapear estados con underscore para consistencia
df_clima['Estado'] = df_clima['Estado'].replace({
    'Quintana Roo': 'Quintana_Roo',
    'Veracruz de Ignacio de la Llave': 'Veracruz'
})

# Filtrar solo los estados del Sur
df_clima = df_clima[df_clima['Estado'].isin(ESTADOS_SUR)].copy()
df_clima['Anio'] = df_clima['Fecha'].dt.year
df_clima['Mes']  = df_clima['Fecha'].dt.month
print(f'  Tras filtro Sur: {df_clima.shape}')

# ══════════════════════════════════════════════════════════════════════════
# 1-B  SEMARNAT – Filtro de Aire (Diferenciador Industrial)
# ══════════════════════════════════════════════════════════════════════════
df_aire = pd.read_csv(PATH_AIRE, encoding='latin1')
print(f'\n✓ SEMARNAT cargado: {df_aire.shape}')

# Mapear nombres de estado
df_aire['Entidad'] = df_aire['Entidad'].replace({
    'Quintana Roo': 'Quintana_Roo',
    'Veracruz de Ignacio de la Llave': 'Veracruz'
})

# PRIMERO: filtrar solo Fuentes fijas (industria petrolera/energética)
df_aire_fijas = df_aire[df_aire['Tipo_de_Fuente'] == 'Fuentes fijas'].copy()
print(f'  Fuentes fijas filtradas: {df_aire_fijas.shape[0]} registros')

# Filtrar estados del sur
df_aire_fijas = df_aire_fijas[df_aire_fijas['Entidad'].isin(ESTADOS_SUR)]
print(f'  Fuentes fijas en Sur: {df_aire_fijas.shape[0]} registros')

# Convertir columnas a numérico
df_aire_fijas['PM_2_5'] = pd.to_numeric(df_aire_fijas['PM_2_5'], errors='coerce')
df_aire_fijas['SO_2']   = pd.to_numeric(df_aire_fijas['SO_2'],   errors='coerce')

# Agrupar por Estado → media de PM_2_5 y SO_2
aire_agrupado = (df_aire_fijas
                 .groupby('Entidad')[['PM_2_5', 'SO_2']]
                 .mean()
                 .reset_index()
                 .rename(columns={'Entidad': 'Estado'}))

print(f'\n  ► Emisiones industriales (media Fuentes fijas) por estado:')
print(aire_agrupado.to_string(index=False))

# ══════════════════════════════════════════════════════════════════════════
# 1-C  CONAGUA – Datos mensuales
# ══════════════════════════════════════════════════════════════════════════
df_conagua = pd.read_csv(PATH_CONAGUA)
df_conagua['PERIODO'] = pd.to_datetime(df_conagua['PERIODO'])
print(f'\n✓ CONAGUA cargado: {df_conagua.shape}')

# Mapear estados
df_conagua['ENTIDAD'] = df_conagua['ENTIDAD'].replace({
    'Quintana Roo': 'Quintana_Roo',
    'Veracruz de Ignacio de la Llave': 'Veracruz',
    'Veracruz': 'Veracruz'
})

# Filtrar estados del Sur
df_conagua = df_conagua[df_conagua['ENTIDAD'].isin(ESTADOS_SUR)].copy()

df_conagua['Anio'] = df_conagua['PERIODO'].dt.year
df_conagua['Mes']  = df_conagua['PERIODO'].dt.month

# Agrupar por Año, Mes, Estado → media de MINIMA y PRECIPITACION
conagua_agrupado = (df_conagua
                    .groupby(['Anio', 'Mes', 'ENTIDAD'])[['MINIMA', 'PRECIPITACION']]
                    .mean()
                    .reset_index()
                    .rename(columns={
                        'ENTIDAD': 'Estado',
                        'MINIMA': 'Temp_Min_CONAGUA',
                        'PRECIPITACION': 'Precip_CONAGUA'
                    }))

print(f'  CONAGUA agrupado: {conagua_agrupado.shape}')

# ══════════════════════════════════════════════════════════════════════════
# 1-D  Fusión de datasets
# ══════════════════════════════════════════════════════════════════════════
# Merge CONAGUA (mensual) sobre la base diaria
df_merged = df_clima.merge(
    conagua_agrupado,
    on=['Anio', 'Mes', 'Estado'],
    how='left'
)

# Merge SEMARNAT (estático por estado, no tiene fecha)
df_merged = df_merged.merge(
    aire_agrupado,
    on='Estado',
    how='left'
)

print(f'\n✓ Dataset fusionado: {df_merged.shape}')
print(f'  Columnas: {df_merged.columns.tolist()}')
print(f'  Nulos antes de interpolar:\n{df_merged.isnull().sum()}')

# ══════════════════════════════════════════════════════════════════════════
# 1-E  Manejo de gaps: interpolate + bfill
# ══════════════════════════════════════════════════════════════════════════
cols_numéricas = ['Precipitacion_mm', 'Radiacion_Wm2', 'Temp_Max', 'Temp_Min',
                  'Temp_Min_CONAGUA', 'Precip_CONAGUA', 'PM_2_5', 'SO_2']

df_merged = df_merged.sort_values(['Estado', 'Fecha']).reset_index(drop=True)

for estado in ESTADOS_SUR:
    mask = df_merged['Estado'] == estado
    for col in cols_numéricas:
        if col in df_merged.columns:
            try:
                df_merged.loc[mask, col] = (
                    df_merged.loc[mask, col]
                    .interpolate(method='spline', order=2)
                )
            except Exception:
                df_merged.loc[mask, col] = (
                    df_merged.loc[mask, col]
                    .interpolate(method='linear')
                )
            df_merged.loc[mask, col] = df_merged.loc[mask, col].bfill()

# Rellenar cualquier restante
df_merged[cols_numéricas] = df_merged[cols_numéricas].ffill().bfill()

print(f'\n  Nulos después de interpolar:\n{df_merged.isnull().sum()}')

# Guardar dataset propio
df_merged.to_csv(PATH_SAVE, index=False)
print(f'\n✓ Dataset propio guardado en: {PATH_SAVE}')
print(f'  Filas: {len(df_merged):,}  |  Columnas: {df_merged.shape[1]}')


# ══════════════════════════════════════════════════════════════════════════
#  PASO 2 ─ Exploración Geoespacial y EDA
# ══════════════════════════════════════════════════════════════════════════
print('\n' + '=' * 80)
print('  PASO 2 ─ Exploración Geoespacial y EDA')
print('=' * 80)

# Cargar dataset propio
df = pd.read_csv(PATH_SAVE, parse_dates=['Fecha'])

# Variable amplitud térmica
df['amplitud_termica'] = df['Temp_Max'] - df['Temp_Min']

# ── 2-A  Lectura del KMZ con geopandas + fiona ──────────────────────────
import fiona
# Habilitar driver KML (compatibilidad con varias versiones de fiona)
try:
    fiona.drv_support.supported_drivers['KML'] = 'rw'
except AttributeError:
    try:
        fiona.supported_drivers['KML'] = 'rw'
    except Exception:
        pass  # algunas versiones no requieren habilitación manual

import geopandas as gpd
import folium

print('\n  Leyendo archivo KMZ...')
try:
    # KMZ es un ZIP que contiene un KML
    layers = fiona.listlayers(f'zip://{PATH_KMZ}')
    print(f'  Capas encontradas: {layers}')
    gdf = gpd.read_file(f'zip://{PATH_KMZ}', driver='KML', layer=layers[0])
except Exception:
    try:
        gdf = gpd.read_file(f'zip://{PATH_KMZ}')
    except Exception:
        try:
            gdf = gpd.read_file(PATH_KMZ, driver='KML')
        except Exception as e:
            print(f'  ⚠  No se pudo leer el KMZ directamente: {e}')
            print('  → Intentando con zipfile...')
            import zipfile
            import tempfile
            with zipfile.ZipFile(PATH_KMZ, 'r') as z:
                kml_files = [f for f in z.namelist() if f.endswith('.kml')]
                if kml_files:
                    tmpdir = tempfile.mkdtemp()
                    z.extract(kml_files[0], tmpdir)
                    kml_path = os.path.join(tmpdir, kml_files[0])
                    gdf = gpd.read_file(kml_path, driver='KML')
                else:
                    gdf = None
                    print('  ✗ No se encontraron archivos KML dentro del KMZ')

# Bounding box approximado para estados del Sur de México
# Lat: ~14.5 a ~20.5,  Lon: ~-98 a ~-86
SUR_BOUNDS = {
    'lat_min': 14.0, 'lat_max': 20.5,
    'lon_min': -98.5, 'lon_max': -86.0
}

if gdf is not None and len(gdf) > 0:
    print(f'  ✓ GeoDataFrame cargado: {gdf.shape}')

    # Extraer coordenadas
    gdf['lon'] = gdf.geometry.x
    gdf['lat'] = gdf.geometry.y

    # Filtrar estaciones que caen en los estados del Sur
    gdf_sur = gdf[
        (gdf['lat'] >= SUR_BOUNDS['lat_min']) &
        (gdf['lat'] <= SUR_BOUNDS['lat_max']) &
        (gdf['lon'] >= SUR_BOUNDS['lon_min']) &
        (gdf['lon'] <= SUR_BOUNDS['lon_max'])
    ].copy()

    # Tomar una muestra representativa
    n_sample = min(100, len(gdf_sur))
    gdf_sample = gdf_sur.sample(n=n_sample, random_state=42) if len(gdf_sur) > n_sample else gdf_sur
    print(f'  Estaciones en zona Sur: {len(gdf_sur)} → muestra de {len(gdf_sample)}')

    # ── 2-B  Mapa Folium ────────────────────────────────────────────────
    centro = [17.5, -92.5]
    mapa = folium.Map(location=centro, zoom_start=6,
                      tiles='CartoDB positron')

    for _, row in gdf_sample.iterrows():
        nombre = row.get('Name', row.get('name', 'Estación'))
        folium.CircleMarker(
            location=[row['lat'], row['lon']],
            radius=5, color='#1a9641', fill=True,
            fill_color='#a6d96a', fill_opacity=0.8,
            popup=f"<b>{nombre}</b><br>Lat: {row['lat']:.4f}<br>Lon: {row['lon']:.4f}"
        ).add_to(mapa)

    # Título
    title_html = '''
    <div style="position:fixed; top:10px; left:50%; transform:translateX(-50%);
                z-index:9999; background:rgba(0,0,0,0.7); color:#fff;
                padding:10px 20px; border-radius:8px; font-size:16px;">
        🌧️ Estaciones Climatológicas — Sur / Sureste de México
    </div>
    '''
    mapa.get_root().html.add_child(folium.Element(title_html))

    map_path = os.path.join(BASE_DIR, 'mapa_estaciones.html')
    mapa.save(map_path)
    print(f'  ✓ Mapa guardado: {map_path}')
else:
    print('  ⚠  Se omite mapa (no se logró cargar KMZ)')

# ── 2-C  Heatmap de correlación ─────────────────────────────────────────
cols_corr = ['Precipitacion_mm', 'Radiacion_Wm2', 'Temp_Max', 'Temp_Min',
             'amplitud_termica', 'Temp_Min_CONAGUA', 'Precip_CONAGUA',
             'PM_2_5', 'SO_2']

fig, ax = plt.subplots(figsize=(12, 9))
corr = df[cols_corr].corr()
mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f',
            cmap='crest', linewidths=0.5,
            square=True, ax=ax,
            cbar_kws={'shrink': 0.8})
ax.set_title('Correlación — Variables Climáticas e Industriales (Sur/Sureste)',
             fontsize=14, fontweight='bold', pad=15)
plt.tight_layout()
heatmap_path = os.path.join(BASE_DIR, 'heatmap_correlacion.png')
plt.savefig(heatmap_path, dpi=150)
plt.close()
print(f'  ✓ Heatmap guardado: {heatmap_path}')


# ══════════════════════════════════════════════════════════════════════════
#  PASO 3 ─ Preprocesamiento
# ══════════════════════════════════════════════════════════════════════════
print('\n' + '=' * 80)
print('  PASO 3 ─ Preprocesamiento')
print('=' * 80)

# 3-A  Binarizar lluvia
df['Lluvia'] = (df['Precipitacion_mm'] > 0).astype(int)
print(f'\n  Distribución de Lluvia:\n{df["Lluvia"].value_counts()}')
print(f'  Proporción lluvia: {df["Lluvia"].mean():.2%}')

# 3-B  Rezagos temporales (lags)
df = df.sort_values(['Estado', 'Fecha']).reset_index(drop=True)

for lag in [1, 2]:
    df[f'Radiacion_lag{lag}'] = df.groupby('Estado')['Radiacion_Wm2'].shift(lag)
    df[f'SO_2_lag{lag}']      = df.groupby('Estado')['SO_2'].shift(lag)

# Llenar NaNs de lags
df = df.bfill()

# 3-C  Features finales
features = [
    'Radiacion_Wm2', 'Temp_Max', 'Temp_Min', 'amplitud_termica',
    'Temp_Min_CONAGUA', 'Precip_CONAGUA',
    'PM_2_5', 'SO_2',
    'Radiacion_lag1', 'Radiacion_lag2',
    'SO_2_lag1', 'SO_2_lag2'
]

target = 'Lluvia'

# 3-D  Split temporal
df['Anio'] = df['Fecha'].dt.year
df_train = df[df['Anio'] <= 2019].copy()
df_test  = df[df['Anio'] >= 2020].copy()

print(f'\n  Train: {len(df_train):,} registros ({df_train["Anio"].min()}-{df_train["Anio"].max()})')
print(f'  Test:  {len(df_test):,} registros ({df_test["Anio"].min()}-{df_test["Anio"].max()})')

X_train = df_train[features].values
X_test  = df_test[features].values
y_train = df_train[target].values
y_test  = df_test[target].values

# 3-E  Escalar
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

print(f'  Features escalados: {X_train_s.shape[1]}')


# ══════════════════════════════════════════════════════════════════════════
#  PASO 4 ─ Modelos (≥4 algoritmos)
# ══════════════════════════════════════════════════════════════════════════
print('\n' + '=' * 80)
print('  PASO 4 ─ Entrenamiento de Modelos')
print('=' * 80)

resultados = {}   # nombre → {y_pred, y_proba, model}

# ────────────────────────────────────────────────────────────────────────
# 4-A  Support Vector Machine (SVC)
# ────────────────────────────────────────────────────────────────────────
print('\n  ► Entrenando SVC ...')
svc = SVC(kernel='rbf', C=1.0, probability=True, random_state=42)
svc.fit(X_train_s, y_train)
y_pred_svc  = svc.predict(X_test_s)
y_proba_svc = svc.predict_proba(X_test_s)[:, 1]
resultados['SVC'] = {'y_pred': y_pred_svc, 'y_proba': y_proba_svc, 'model': svc}
print('    ✓ SVC entrenado')

# ────────────────────────────────────────────────────────────────────────
# 4-B  Decision Tree Classifier
# ────────────────────────────────────────────────────────────────────────
print('\n  ► Entrenando Decision Tree ...')
dt = DecisionTreeClassifier(max_depth=10, min_samples_split=20,
                            random_state=42)
dt.fit(X_train_s, y_train)
y_pred_dt  = dt.predict(X_test_s)
y_proba_dt = dt.predict_proba(X_test_s)[:, 1]
resultados['Decision Tree'] = {'y_pred': y_pred_dt, 'y_proba': y_proba_dt, 'model': dt}
print('    ✓ Decision Tree entrenado')

# ────────────────────────────────────────────────────────────────────────
# 4-C  Multi-Layer Perceptron (MLPClassifier)
# ────────────────────────────────────────────────────────────────────────
print('\n  ► Entrenando MLP Classifier ...')
mlp = MLPClassifier(
    hidden_layer_sizes=(128, 64, 32),
    activation='relu',
    solver='adam',
    max_iter=300,
    early_stopping=True,
    random_state=42,
    verbose=False
)
mlp.fit(X_train_s, y_train)
y_pred_mlp  = mlp.predict(X_test_s)
y_proba_mlp = mlp.predict_proba(X_test_s)[:, 1]
resultados['MLP'] = {'y_pred': y_pred_mlp, 'y_proba': y_proba_mlp, 'model': mlp}
print('    ✓ MLP Classifier entrenado')

# ────────────────────────────────────────────────────────────────────────
# 4-D  Red Neuronal GRU (Gated Recurrent Unit)
# ────────────────────────────────────────────────────────────────────────
print('\n  ► Entrenando GRU (Red Neuronal Recurrente) ...')

# Crear secuencias 3D para GRU: (samples, timesteps, features)
SEQ_LEN = 7  # ventana de 7 días

def crear_secuencias(X, y, seq_len):
    Xs, ys = [], []
    for i in range(seq_len, len(X)):
        Xs.append(X[i - seq_len:i])
        ys.append(y[i])
    return np.array(Xs), np.array(ys)

X_train_seq, y_train_seq = crear_secuencias(X_train_s, y_train, SEQ_LEN)
X_test_seq,  y_test_seq  = crear_secuencias(X_test_s,  y_test,  SEQ_LEN)

print(f'    Secuencias train: {X_train_seq.shape}')
print(f'    Secuencias test:  {X_test_seq.shape}')

# Construir modelo GRU
gru_model = Sequential([
    GRU(64, return_sequences=True, input_shape=(SEQ_LEN, X_train_s.shape[1])),
    Dropout(0.3),
    GRU(32, return_sequences=False),
    Dropout(0.3),
    Dense(16, activation='relu'),
    Dense(1, activation='sigmoid')
])

gru_model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

early_stop = EarlyStopping(monitor='val_loss', patience=5,
                           restore_best_weights=True, verbose=0)

history = gru_model.fit(
    X_train_seq, y_train_seq,
    epochs=30,
    batch_size=256,
    validation_split=0.15,
    callbacks=[early_stop],
    verbose=1
)

y_proba_gru = gru_model.predict(X_test_seq, verbose=0).flatten()
y_pred_gru  = (y_proba_gru >= 0.5).astype(int)
resultados['GRU'] = {'y_pred': y_pred_gru, 'y_proba': y_proba_gru, 'model': gru_model}
print('    ✓ GRU entrenado')


# ══════════════════════════════════════════════════════════════════════════
#  PASO 5 ─ Evaluación y Visuales
# ══════════════════════════════════════════════════════════════════════════
print('\n' + '=' * 80)
print('  PASO 5 ─ Evaluación y Visuales')
print('=' * 80)

# Los targets para GRU son recortados por la ventana de secuencia
y_test_dict = {}
for nombre in resultados:
    if nombre == 'GRU':
        y_test_dict[nombre] = y_test_seq
    else:
        y_test_dict[nombre] = y_test

# ── 5-A  Métricas ───────────────────────────────────────────────────────
print('\n  ╔════════════════════════════════════════════════════════════╗')
print('  ║           MÉTRICAS DE EVALUACIÓN POR MODELO              ║')
print('  ╠══════════════════╦═══════════╦══════════╦════════════════╣')
print('  ║  Modelo          ║ Accuracy  ║ F1-Score ║   AUC-ROC     ║')
print('  ╠══════════════════╬═══════════╬══════════╬════════════════╣')

metricas = {}
for nombre, res in resultados.items():
    yt = y_test_dict[nombre]
    acc = accuracy_score(yt, res['y_pred'])
    f1  = f1_score(yt, res['y_pred'], average='weighted')
    try:
        auc = roc_auc_score(yt, res['y_proba'])
    except Exception:
        auc = 0.0
    metricas[nombre] = {'Accuracy': acc, 'F1': f1, 'AUC': auc}
    print(f'  ║  {nombre:<16} ║  {acc:.4f}  ║  {f1:.4f} ║    {auc:.4f}      ║')

print('  ╚══════════════════╩═══════════╩══════════╩════════════════╝')

# ── 5-B  Matrices de confusión ───────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 11))
paletas = ['Blues', 'Greens', 'Blues', 'Greens']

for idx, (nombre, res) in enumerate(resultados.items()):
    ax = axes[idx // 2][idx % 2]
    yt = y_test_dict[nombre]
    cm = confusion_matrix(yt, res['y_pred'])
    sns.heatmap(cm, annot=True, fmt='d', cmap=paletas[idx],
                ax=ax, square=True,
                xticklabels=['No Lluvia', 'Lluvia'],
                yticklabels=['No Lluvia', 'Lluvia'],
                cbar_kws={'shrink': 0.7})
    acc = metricas[nombre]['Accuracy']
    f1  = metricas[nombre]['F1']
    ax.set_title(f'{nombre}\nAcc: {acc:.3f} | F1: {f1:.3f}',
                 fontsize=12, fontweight='bold')
    ax.set_xlabel('Predicción')
    ax.set_ylabel('Real')

plt.suptitle('Matrices de Confusión — Modelos de Predicción de Lluvia (Sur/Sureste)',
             fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
cm_path = os.path.join(BASE_DIR, 'matrices_confusion.png')
plt.savefig(cm_path, dpi=150, bbox_inches='tight')
plt.close()
print(f'\n  ✓ Matrices de confusión guardadas: {cm_path}')

# ── 5-C  Gráfica de Radar (Spider chart) comparando F1-Scores ────────
modelos_nombres = list(metricas.keys())
f1_scores   = [metricas[m]['F1']       for m in modelos_nombres]
acc_scores  = [metricas[m]['Accuracy'] for m in modelos_nombres]
auc_scores  = [metricas[m]['AUC']      for m in modelos_nombres]

categorias = ['F1-Score', 'Accuracy', 'AUC-ROC']
N = len(categorias)
angulos = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
angulos += angulos[:1]

fig, ax = plt.subplots(figsize=(9, 9), subplot_kw=dict(polar=True))
colores = ['#2196F3', '#4CAF50', '#FF9800', '#E91E63']

for i, modelo in enumerate(modelos_nombres):
    valores = [metricas[modelo]['F1'],
               metricas[modelo]['Accuracy'],
               metricas[modelo]['AUC']]
    valores += valores[:1]
    ax.plot(angulos, valores, 'o-', linewidth=2.5, color=colores[i],
            label=modelo, markersize=8)
    ax.fill(angulos, valores, alpha=0.12, color=colores[i])

ax.set_thetagrids(np.degrees(angulos[:-1]), categorias, fontsize=12)
ax.set_ylim(0, 1)
ax.set_title('Comparación de Modelos — Radar (Sur/Sureste)',
             fontsize=14, fontweight='bold', pad=25)
ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=11)
plt.tight_layout()
radar_path = os.path.join(BASE_DIR, 'radar_comparacion.png')
plt.savefig(radar_path, dpi=150, bbox_inches='tight')
plt.close()
print(f'  ✓ Gráfica Radar guardada: {radar_path}')

# ── 5-D  Feature Importance (Decision Tree) ──────────────────────────────
importances = dt.feature_importances_
feat_imp = pd.DataFrame({
    'Feature': features,
    'Importance': importances
}).sort_values('Importance', ascending=True)

fig, ax = plt.subplots(figsize=(10, 8))

# Colorear barras según tipo: industria vs clima
colores_bars = []
industrial = ['PM_2_5', 'SO_2', 'SO_2_lag1', 'SO_2_lag2']
for f in feat_imp['Feature']:
    if f in industrial:
        colores_bars.append('#E91E63')   # Rosa/rojo para industrial
    elif 'Radiacion' in f:
        colores_bars.append('#FF9800')   # Naranja para radiación
    else:
        colores_bars.append('#2196F3')   # Azul para otras climáticas

bars = ax.barh(feat_imp['Feature'], feat_imp['Importance'], color=colores_bars,
               edgecolor='white', height=0.7)

# Leyenda manual
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='#E91E63', label='Industrial (PM₂.₅, SO₂)'),
    Patch(facecolor='#FF9800', label='Radiación Solar'),
    Patch(facecolor='#2196F3', label='Climática (Temperatura)')
]
ax.legend(handles=legend_elements, loc='lower right', fontsize=10)

ax.set_xlabel('Importancia', fontsize=12)
ax.set_title('Feature Importance — Decision Tree\nImpacto de Industria vs Radiación en la Selva/Costa Sur',
             fontsize=13, fontweight='bold')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
fi_path = os.path.join(BASE_DIR, 'feature_importance.png')
plt.savefig(fi_path, dpi=150, bbox_inches='tight')
plt.close()
print(f'  ✓ Feature Importance guardada: {fi_path}')

# ── 5-E  Gráfica de barras comparativa (alternativa visual) ─────────────
fig, ax = plt.subplots(figsize=(10, 6))
x = np.arange(len(modelos_nombres))
width = 0.25

b1 = ax.bar(x - width, acc_scores, width, label='Accuracy', color='#2196F3', alpha=0.85)
b2 = ax.bar(x,         f1_scores,  width, label='F1-Score', color='#4CAF50', alpha=0.85)
b3 = ax.bar(x + width, auc_scores, width, label='AUC-ROC',  color='#FF9800', alpha=0.85)

ax.set_ylim(0, 1.1)
ax.set_xticks(x)
ax.set_xticklabels(modelos_nombres, fontsize=11)
ax.set_ylabel('Score', fontsize=12)
ax.set_title('Comparación de Métricas por Modelo — Sur/Sureste de México',
             fontsize=14, fontweight='bold')
ax.legend(fontsize=11)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# Números sobre barras
for bars in [b1, b2, b3]:
    for bar in bars:
        h = bar.get_height()
        ax.annotate(f'{h:.3f}', xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 4), textcoords='offset points',
                    ha='center', fontsize=9, fontweight='bold')

plt.tight_layout()
barras_path = os.path.join(BASE_DIR, 'barras_comparacion.png')
plt.savefig(barras_path, dpi=150, bbox_inches='tight')
plt.close()
print(f'  ✓ Barras comparativas guardadas: {barras_path}')


# ══════════════════════════════════════════════════════════════════════════
#  RESUMEN FINAL
# ══════════════════════════════════════════════════════════════════════════
print('\n' + '=' * 80)
print('  ✅ PROYECTO COMPLETADO EXITOSAMENTE')
print('=' * 80)
print(f'''
  Archivos generados:
    1. {PATH_SAVE}
    2. {os.path.join(BASE_DIR, "mapa_estaciones.html")}
    3. {heatmap_path}
    4. {cm_path}
    5. {radar_path}
    6. {fi_path}
    7. {barras_path}

  Conclusión preliminar:
  ─────────────────────
  La Feature Importance del Decision Tree permite evaluar si las
  variables de contaminación industrial (PM₂.₅ y SO₂ de Fuentes fijas)
  tienen un impacto significativo en los patrones de lluvia comparado
  con factores climáticos como la radiación solar y la amplitud térmica
  en la región selva/costa del Sur de México.
''')
