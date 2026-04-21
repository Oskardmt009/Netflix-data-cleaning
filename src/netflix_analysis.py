"""
=============================================================
 ANÁLISIS EXPLORATORIO Y LIMPIEZA DE DATOS - NETFLIX TITLES
=============================================================
Dataset: netflix_titles.csv
Columnas: show_id, type, title, director, cast, country,
          date_added, release_year, rating, duration,
          listed_in, description
=============================================================
"""

# ─── 0. IMPORTACIONES ────────────────────────────────────────────────────────
import re
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.impute import SimpleImputer

warnings.filterwarnings("ignore")

# ── Stopwords en inglés (incluidas directamente para no depender de red)
ENGLISH_STOPWORDS = {
    "i","me","my","myself","we","our","ours","ourselves","you","your","yours",
    "yourself","yourselves","he","him","his","himself","she","her","hers",
    "herself","it","its","itself","they","them","their","theirs","themselves",
    "what","which","who","whom","this","that","these","those","am","is","are",
    "was","were","be","been","being","have","has","had","having","do","does",
    "did","doing","a","an","the","and","but","if","or","because","as","until",
    "while","of","at","by","for","with","about","against","between","into",
    "through","during","before","after","above","below","to","from","up","down",
    "in","out","on","off","over","under","again","further","then","once","here",
    "there","when","where","why","how","all","both","each","few","more","most",
    "other","some","such","no","nor","not","only","own","same","so","than","too",
    "very","s","t","can","will","just","don","should","now","d","ll","m","o",
    "re","ve","y","ain","aren","couldn","didn","doesn","hadn","hasn","haven",
    "isn","ma","mightn","mustn","needn","shan","shouldn","wasn","weren","won",
    "wouldn","his","her","its","their","whose","would","could","might","shall",
}

class SimpleStemmer:
    """Stemmer básico basado en reglas (sin dependencias externas)."""
    SUFFIXES = ["ing","tion","tions","ed","ly","er","est","ness","ment","ble","ful","less"]

    def stem(self, word):
        w = word.lower()
        for suf in self.SUFFIXES:
            if w.endswith(suf) and len(w) - len(suf) > 3:
                return w[: -len(suf)]
        return w

# Configuración visual global
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({"figure.dpi": 110, "axes.titlesize": 13})

# ─── 1. CARGA DEL DATASET ────────────────────────────────────────────────────
print("=" * 60)
print("1. CARGA DEL DATASET")
print("=" * 60)

df = pd.read_csv("netflix_titles.csv")

print(f"Filas    : {df.shape[0]}")
print(f"Columnas : {df.shape[1]}")
print("\nPrimeras filas:")
print(df.head(3).to_string())

# ─── 2. ANÁLISIS EXPLORATORIO INICIAL ────────────────────────────────────────
print("\n" + "=" * 60)
print("2. ANÁLISIS EXPLORATORIO INICIAL")
print("=" * 60)

# 2.1 Tipos de datos
print("\n── Tipos de datos ──")
print(df.dtypes)

# 2.2 Estadísticas básicas de columnas numéricas
print("\n── Estadísticas descriptivas (numéricas) ──")
print(df.describe())

# 2.3 Valores nulos absolutos y porcentuales
print("\n── Valores nulos ──")
nulls = df.isnull().sum()
nulls_pct = (nulls / len(df) * 100).round(2)
null_df = pd.DataFrame({"Nulos": nulls, "Porcentaje (%)": nulls_pct})
null_df = null_df[null_df["Nulos"] > 0].sort_values("Porcentaje (%)", ascending=False)
print(null_df)

# 2.4 Duplicados
n_dup = df.duplicated().sum()
print(f"\nFilas duplicadas: {n_dup}")

# 2.5 Distribución de la variable objetivo
print("\n── Distribución de 'type' ──")
print(df["type"].value_counts())

# ── Visualización: mapa de calor de nulos
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

sns.heatmap(df.isnull(), cbar=False, yticklabels=False,
            cmap="viridis", ax=axes[0])
axes[0].set_title("Mapa de valores nulos")
axes[0].set_xlabel("Columnas")

null_df["Porcentaje (%)"].plot(kind="barh", color="steelblue", ax=axes[1])
axes[1].set_title("% de nulos por columna")
axes[1].set_xlabel("Porcentaje (%)")

plt.tight_layout()
plt.savefig("01_valores_nulos.png")
plt.close()
print("\n[Guardado] 01_valores_nulos.png")

# ─── 3. LIMPIEZA Y TRANSFORMACIONES ──────────────────────────────────────────
print("\n" + "=" * 60)
print("3. LIMPIEZA Y TRANSFORMACIONES")
print("=" * 60)

df_clean = df.copy()

# ── 3.1 Eliminar duplicados exactos
df_clean.drop_duplicates(inplace=True)
print(f"Filas tras eliminar duplicados: {len(df_clean)}")

# ── 3.2 Datos temporales: parsear 'date_added'
print("\n── 3.2 Transformación de fechas (date_added) ──")

# Algunos valores tienen espacios extra; los eliminamos antes de parsear
df_clean["date_added"] = df_clean["date_added"].str.strip()

df_clean["date_added_parsed"] = pd.to_datetime(
    df_clean["date_added"], format="%B %d, %Y", errors="coerce"
)

# Extraemos componentes temporales útiles
df_clean["year_added"]  = df_clean["date_added_parsed"].dt.year
df_clean["month_added"] = df_clean["date_added_parsed"].dt.month
df_clean["day_added"]   = df_clean["date_added_parsed"].dt.day

n_date_null = df_clean["date_added_parsed"].isnull().sum()
print(f"Fechas no parseadas (NaT): {n_date_null}")
print(df_clean[["date_added", "date_added_parsed", "year_added", "month_added"]].head(4))

# ── 3.3 Imputación de valores faltantes
print("\n── 3.3 Imputación de valores faltantes ──")

# Columnas de texto con nulos: se rellena con 'Unknown'
text_cols_to_fill = ["director", "cast", "country", "rating"]
for col in text_cols_to_fill:
    n_before = df_clean[col].isnull().sum()
    df_clean[col].fillna("Unknown", inplace=True)
    print(f"  {col}: {n_before} nulos → rellenados con 'Unknown'")

# date_added: se elimina la fila si no se pudo parsear
n_before = df_clean["date_added_parsed"].isnull().sum()
df_clean.dropna(subset=["date_added_parsed"], inplace=True)
print(f"  date_added: {n_before} filas eliminadas por fecha inválida")

print(f"\nShape final tras imputación: {df_clean.shape}")

# ── 3.4 Anomalías en 'release_year'
print("\n── 3.4 Detección de anomalías en 'release_year' ──")

current_year = pd.Timestamp.now().year
ry_min = df_clean["release_year"].min()
ry_max = df_clean["release_year"].max()
print(f"Rango release_year: {ry_min} – {ry_max}")

# Marcamos como anómalos años fuera del rango razonable [1900, año_actual]
anomalous_year = df_clean[
    (df_clean["release_year"] < 1900) | (df_clean["release_year"] > current_year)
]
print(f"Registros con año anómalo: {len(anomalous_year)}")

# Visualizamos distribución
fig, ax = plt.subplots(figsize=(10, 4))
df_clean["release_year"].hist(bins=40, color="steelblue", edgecolor="white", ax=ax)
ax.set_title("Distribución de release_year")
ax.set_xlabel("Año de estreno")
ax.set_ylabel("Cantidad de títulos")
plt.tight_layout()
plt.savefig("02_release_year.png")
plt.close()
print("[Guardado] 02_release_year.png")

# ── 3.5 Transformación de 'duration' en valores numéricos
print("\n── 3.5 Transformación de 'duration' ──")

# Películas: "90 min" → 90   |   Series: "2 Seasons" → 2
def parse_duration(row):
    """Extrae el valor numérico de 'duration' según el tipo de contenido."""
    if pd.isnull(row["duration"]):
        return np.nan
    match = re.search(r"(\d+)", str(row["duration"]))
    return int(match.group(1)) if match else np.nan

df_clean["duration_value"] = df_clean.apply(parse_duration, axis=1)
df_clean["duration_unit"]  = df_clean["duration"].str.extract(r"(\D+)").iloc[:, 0].str.strip()

# Nulos en duration_value
n_dur_null = df_clean["duration_value"].isnull().sum()
print(f"Nulos en duration_value: {n_dur_null}")

# Imputamos la mediana por tipo de contenido
for tipo in df_clean["type"].unique():
    mediana = df_clean.loc[df_clean["type"] == tipo, "duration_value"].median()
    mask = (df_clean["type"] == tipo) & (df_clean["duration_value"].isnull())
    df_clean.loc[mask, "duration_value"] = mediana
    print(f"  Mediana de duración para {tipo}: {mediana}")

# ─── 4. TÉCNICAS UNIVARIADAS ──────────────────────────────────────────────────
print("\n" + "=" * 60)
print("4. TÉCNICAS UNIVARIADAS")
print("=" * 60)

# ── 4.1 Normalización (Min-Max) de release_year y duration_value
print("\n── 4.1 Normalización Min-Max ──")

scaler = MinMaxScaler()
cols_to_scale = ["release_year", "duration_value"]
df_clean[[c + "_norm" for c in cols_to_scale]] = scaler.fit_transform(
    df_clean[cols_to_scale]
)
print(df_clean[["release_year", "release_year_norm",
                "duration_value", "duration_value_norm"]].head(4))

# ── 4.2 Discretización de 'release_year' en décadas
print("\n── 4.2 Discretización en décadas ──")

bins   = list(range(1940, 2030, 10))
labels = [f"{b}s" for b in bins[:-1]]

df_clean["decade"] = pd.cut(
    df_clean["release_year"],
    bins=bins,
    labels=labels,
    right=False,
    include_lowest=True
)
print(df_clean["decade"].value_counts().sort_index())

# ── 4.3 Codificación (Label Encoding) de variables categóricas
print("\n── 4.3 Label Encoding ──")

le = LabelEncoder()
df_clean["type_encoded"]   = le.fit_transform(df_clean["type"])
df_clean["rating_encoded"] = le.fit_transform(df_clean["rating"])

print(dict(zip(le.classes_, le.transform(le.classes_))))

# ── 4.4 Visualizaciones univariadas
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

df_clean["type"].value_counts().plot(kind="bar", color=["#2196F3","#FF9800"],
                                      edgecolor="white", ax=axes[0])
axes[0].set_title("Tipo de contenido")
axes[0].set_xlabel("")

decade_counts = df_clean["decade"].value_counts().sort_index()
decade_counts.plot(kind="bar", color="teal", edgecolor="white", ax=axes[1])
axes[1].set_title("Contenido por década")
axes[1].set_xlabel("Década")

(df_clean[df_clean["type"] == "Movie"]["duration_value"]
 .plot(kind="hist", bins=30, color="coral", edgecolor="white", ax=axes[2]))
axes[2].set_title("Duración películas (min)")
axes[2].set_xlabel("Minutos")

plt.tight_layout()
plt.savefig("03_univariadas.png")
plt.close()
print("[Guardado] 03_univariadas.png")

# ─── 5. PROCESAMIENTO DE TEXTO (NLP) ─────────────────────────────────────────
print("\n" + "=" * 60)
print("5. PROCESAMIENTO DE TEXTO (NLP) — columna 'description'")
print("=" * 60)

stop_words = ENGLISH_STOPWORDS
stemmer    = SimpleStemmer()

def limpiar_texto(texto):
    """
    Pipeline NLP para la columna 'description':
    1. Minúsculas
    2. Elimina caracteres no alfabéticos (regex)
    3. Tokenización simple (split por espacios)
    4. Eliminación de stopwords
    5. Stemming con reglas básicas de sufijos
    """
    if pd.isnull(texto):
        return ""
    # 1. Minúsculas
    texto = texto.lower()
    # 2. Solo letras (elimina números, puntuación, caracteres especiales)
    texto = re.sub(r"[^a-záéíóúñü\s]", " ", texto)
    # 3. Normalización de espacios múltiples
    texto = re.sub(r"\s+", " ", texto).strip()
    # 4. Tokenización
    tokens = texto.split()
    # 5. Stopwords + Stemming
    tokens = [stemmer.stem(t) for t in tokens if t not in stop_words and len(t) > 2]
    return " ".join(tokens)

df_clean["description_clean"] = df_clean["description"].apply(limpiar_texto)

print("Ejemplo de descripción original:")
print(df_clean["description"].iloc[0])
print("\nDescripción limpia:")
print(df_clean["description_clean"].iloc[0])

# Longitud del texto antes y después
df_clean["desc_len_original"] = df_clean["description"].str.split().str.len()
df_clean["desc_len_clean"]    = df_clean["description_clean"].str.split().str.len()

print(f"\nLongitud media original : {df_clean['desc_len_original'].mean():.1f} palabras")
print(f"Longitud media limpia   : {df_clean['desc_len_clean'].mean():.1f} palabras")

# Top 20 palabras más frecuentes en descripciones limpias
from collections import Counter
all_words = " ".join(df_clean["description_clean"]).split()
word_freq = Counter(all_words).most_common(20)
words, freqs = zip(*word_freq)

fig, ax = plt.subplots(figsize=(10, 5))
ax.barh(words[::-1], freqs[::-1], color="slateblue")
ax.set_title("Top 20 palabras más frecuentes (descripciones)")
ax.set_xlabel("Frecuencia")
plt.tight_layout()
plt.savefig("04_top_palabras.png")
plt.close()
print("[Guardado] 04_top_palabras.png")

# ─── 6. TÉCNICAS MULTIVARIADAS: PCA y t-SNE ───────────────────────────────────
print("\n" + "=" * 60)
print("6. TÉCNICAS MULTIVARIADAS — PCA y t-SNE")
print("=" * 60)

# Construimos matriz de características numéricas para reducción de dimensiones
features = ["release_year_norm", "duration_value_norm",
            "type_encoded", "rating_encoded",
            "month_added", "day_added"]

df_model = df_clean[features + ["type"]].dropna()
X = df_model[features].values
y_label = df_model["type"].values

print(f"Matriz de entrada: {X.shape}")

# ── 6.1 PCA
print("\n── 6.1 PCA ──")
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X)

var_exp = pca.explained_variance_ratio_ * 100
print(f"Varianza explicada — PC1: {var_exp[0]:.1f}%  |  PC2: {var_exp[1]:.1f}%")
print(f"Varianza total explicada : {sum(var_exp):.1f}%")

# ── 6.2 t-SNE (muestra de 2 000 registros para velocidad)
print("\n── 6.2 t-SNE (sample=2000) ──")
sample_idx = np.random.default_rng(42).choice(len(X), size=min(2000, len(X)), replace=False)
X_sample   = X[sample_idx]
y_sample   = y_label[sample_idx]

tsne = TSNE(n_components=2, perplexity=30, random_state=42, max_iter=500)
X_tsne = tsne.fit_transform(X_sample)

# ── Visualización: PCA + t-SNE lado a lado
color_map = {"Movie": "#2196F3", "TV Show": "#FF9800"}

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

for tipo, color in color_map.items():
    mask = y_label == tipo
    axes[0].scatter(X_pca[mask, 0], X_pca[mask, 1],
                    c=color, label=tipo, alpha=0.4, s=15)
axes[0].set_title(f"PCA  (var. explicada: {sum(var_exp):.1f}%)")
axes[0].set_xlabel(f"PC1 ({var_exp[0]:.1f}%)")
axes[0].set_ylabel(f"PC2 ({var_exp[1]:.1f}%)")
axes[0].legend()

for tipo, color in color_map.items():
    mask = y_sample == tipo
    axes[1].scatter(X_tsne[mask, 0], X_tsne[mask, 1],
                    c=color, label=tipo, alpha=0.4, s=15)
axes[1].set_title("t-SNE (muestra 2 000 registros)")
axes[1].set_xlabel("Dimensión 1")
axes[1].set_ylabel("Dimensión 2")
axes[1].legend()

plt.tight_layout()
plt.savefig("05_pca_tsne.png")
plt.close()
print("[Guardado] 05_pca_tsne.png")

# Varianza acumulada por componente (Scree plot)
pca_full = PCA(random_state=42).fit(X)
cumvar   = np.cumsum(pca_full.explained_variance_ratio_) * 100

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(range(1, len(cumvar) + 1), cumvar, "o-", color="darkorange")
ax.axhline(90, color="gray", linestyle="--", label="90% varianza")
ax.set_title("Varianza acumulada explicada (PCA)")
ax.set_xlabel("Número de componentes")
ax.set_ylabel("Varianza acumulada (%)")
ax.legend()
plt.tight_layout()
plt.savefig("06_scree_plot.png")
plt.close()
print("[Guardado] 06_scree_plot.png")

# ─── 7. EXPORTAR DATASET LIMPIO ──────────────────────────────────────────────
print("\n" + "=" * 60)
print("7. EXPORTAR DATASET LIMPIO")
print("=" * 60)

output_cols = [
    "show_id", "type", "title", "director", "cast", "country",
    "date_added_parsed", "year_added", "month_added", "day_added",
    "release_year", "release_year_norm",
    "rating", "rating_encoded",
    "duration", "duration_value", "duration_value_norm", "duration_unit",
    "decade", "type_encoded",
    "listed_in", "description", "description_clean",
    "desc_len_original", "desc_len_clean",
]

df_final = df_clean[output_cols]
df_final.to_csv("netflix_titles_clean.csv", index=False)
print(f"Dataset limpio exportado: netflix_titles_clean.csv  ({df_final.shape})")

# ─── 8. RESUMEN FINAL ────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("8. RESUMEN EJECUTIVO")
print("=" * 60)

print(f"""
Dataset original  : {df.shape[0]} filas × {df.shape[1]} columnas
Dataset limpio    : {df_final.shape[0]} filas × {df_final.shape[1]} columnas
Filas eliminadas  : {df.shape[0] - df_final.shape[0]}

Acciones aplicadas:
  ✔ Eliminación de duplicados exactos
  ✔ Imputación de texto con 'Unknown' (director, cast, country, rating)
  ✔ Eliminación de filas con fecha inválida
  ✔ Parseo y descomposición de date_added  → year/month/day
  ✔ Extracción numérica de duration        → duration_value
  ✔ Normalización Min-Max (release_year, duration_value)
  ✔ Discretización en décadas (decade)
  ✔ Label Encoding (type, rating)
  ✔ Limpieza NLP (regex + stopwords + stemming) en description
  ✔ PCA 2D  — varianza explicada: {sum(var_exp):.1f}%
  ✔ t-SNE 2D (muestra 2 000 registros)

Gráficos guardados:
  01_valores_nulos.png
  02_release_year.png
  03_univariadas.png
  04_top_palabras.png
  05_pca_tsne.png
  06_scree_plot.png
""")
