# 🎬 Netflix Titles — Limpieza y Transformación de Datos

![Python](https://img.shields.io/badge/Python-3.10-3776AB?style=flat&logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-2.x-150458?style=flat&logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-F7931E?style=flat&logo=scikit-learn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=flat&logo=jupyter&logoColor=white)
![Status](https://img.shields.io/badge/Status-Completo-brightgreen?style=flat)

Pipeline completo de **limpieza, transformación y preparación de datos** aplicado al catálogo de Netflix. El proyecto cubre desde el análisis exploratorio inicial hasta técnicas avanzadas como NLP, PCA y t-SNE.

---

## 📋 Descripción del proyecto

El dataset contiene información sobre **8.807 títulos** (películas y series) disponibles en Netflix, incluyendo director, reparto, país, fecha de incorporación, clasificación por edades, duración y descripción.

El objetivo es transformar una base de datos con múltiples problemas de calidad —valores faltantes, formatos incorrectos, variables mezcladas y texto sin procesar— en un dataset limpio y estructurado, listo para análisis más avanzados como sistemas de recomendación o clasificación de contenido.

---

## 📊 Resultados del pipeline

| Métrica | Valor |
|---------|-------|
| Registros originales | 8.807 |
| Registros finales | 8.709 |
| Registros eliminados | 98 (fechas inválidas) |
| Columnas originales | 12 |
| Columnas finales | 25 |
| Películas | 6.131 (70,4%) |
| Series | 2.578 (29,6%) |
| Duración promedio películas | 99,6 minutos |

---

## 🗂️ Estructura del repositorio

```
netflix-data-cleaning/
│
├── netflix_analysis.ipynb     # Notebook principal con todo el análisis
├── netflix_titles.csv         # Dataset original (fuente: Kaggle)
├── netflix_cleaned.csv        # Dataset final procesado
│
├── outputs/
│   ├── 01_valores_nulos.png   # Mapa de calor y % de nulos
│   ├── 03_univariadas.png     # Distribuciones univariadas
│   ├── 04_top_palabras.png    # Top 20 palabras en descripciones
│   └── 05_pca_tsne.png        # Visualización PCA y t-SNE
│
├── requirements.txt
└── README.md
```

---

## 🔧 Pipeline aplicado

### 1. Exploración inicial
- Revisión de tipos de datos, estructura y dimensiones
- Análisis de valores faltantes por columna (6 variables afectadas)
- Detección de duplicados (resultado: 0 duplicados)

### 2. Limpieza de datos
- **Imputación categórica**: variables `director`, `cast`, `country` y `rating` rellenadas con `'Unknown'` para preservar registros sin introducir sesgos
- **Eliminación**: 98 registros con `date_added` inválida o ausente
- **Conversión de fechas**: `date_added` de texto a `datetime`, derivando `year_added`, `month_added` y `day_added`

### 3. Transformación de variables
- Separación de `duration` en `duration_min` (películas) y `num_seasons` (series)
- Imputación de nulos numéricos con la mediana por tipo de contenido

### 4. Técnicas univariadas
- Normalización Min-Max sobre `release_year` y `duration_min`
- Discretización de duración en categorías: `corta`, `media`, `larga`
- Label Encoding de `type` (Movie = 0, TV Show = 1)
- Detección de outliers: películas con duración > 300 minutos

### 5. NLP básico
- Limpieza de texto con expresiones regulares
- Eliminación de stopwords en inglés
- Stemming mediante reglas de sufijos (sin dependencias externas)
- Variable resultante: `clean_description`

### 6. Técnicas multivariadas
- **PCA**: reducción a 2 componentes principales
- **t-SNE**: reducción no lineal sobre muestra de 2.000 registros
- Coordenadas almacenadas en el dataset final (`pca1`, `pca2`, `tsne1`, `tsne2`)

---

## 📈 Visualizaciones

### Valores faltantes
![Valores nulos](outputs/01_valores_nulos.png)

### Distribuciones univariadas
![Univariadas](outputs/03_univariadas.png)

### Palabras más frecuentes en descripciones (post-NLP)
![Top palabras](outputs/04_top_palabras.png)

### PCA y t-SNE
![PCA y t-SNE](outputs/05_pca_tsne.png)

---

## ▶️ Cómo reproducir el análisis

**1. Clona el repositorio**
```bash
git clone https://github.com/tu-usuario/netflix-data-cleaning.git
cd netflix-data-cleaning
```

**2. Instala las dependencias**
```bash
pip install -r requirements.txt
```

**3. Abre el notebook**
```bash
jupyter notebook netflix_analysis.ipynb
```

> También puedes ver el notebook directamente en GitHub sin instalar nada — GitHub renderiza los `.ipynb` automáticamente.

---

## 🗃️ Dataset

Fuente: [Netflix Movies and TV Shows — Kaggle](https://www.kaggle.com/datasets/shivambansal06/netflix-movies-and-tv-shows)

El dataset original no se incluye en este repositorio por tamaño. Descárgalo desde el enlace anterior y colócalo en la raíz del proyecto como `netflix_titles.csv`.

---

## 🚀 Posibles extensiones

- [ ] Sistema de recomendación basado en similitud de descripciones (TF-IDF + similitud coseno)
- [ ] Clasificación automática de géneros a partir del texto
- [ ] Dashboard interactivo con Streamlit
- [ ] Análisis de tendencias temporales en el catálogo

---

## 🛠️ Tecnologías utilizadas

- **Python 3.10**
- **pandas** — manipulación de datos
- **numpy** — operaciones numéricas
- **matplotlib / seaborn** — visualizaciones
- **scikit-learn** — normalización, codificación, PCA, t-SNE
- **re** — procesamiento de texto con expresiones regulares

---

## 📄 Licencia

Este proyecto es de uso educativo y libre para fines de aprendizaje y portafolio.

---

*Desarrollado como actividad formativa — Politécnico Grancolombiano, 2026*
