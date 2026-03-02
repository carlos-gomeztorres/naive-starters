# Predicción de Titularidad Futbolística con Datos Públicos

**Entrega individual — Módulo 4: Machine Learning con Scikit-learn**
Master en Inteligencia Artificial aplicada al Deporte · Sports Data Campus

---

## Pregunta de investigación

> ¿Podemos predecir la probabilidad de titularidad (≥ 60 minutos) de un futbolista utilizando únicamente su huella digital pública?

Los clubes disponen de GPS, biometría y análisis táctico internos. Los observadores externos solo tienen acceso a estadísticas de eventos y minutos jugados. Este proyecto explora hasta dónde llega esa información pública como señal predictiva.

---

## Metodología: CRISP-DM

| Fase | Contenido |
|------|-----------|
| **Business Understanding** | Definición del problema, stakeholders (scouting, fantasy, betting, academia) e hipótesis |
| **Data Understanding** | Exploración del dataset: fuentes, distribuciones, calidad, balance de clases por posición |
| **Data Preparation** | Limpieza, feature engineering (ACWR/workload EWMA, rolling averages) y prevención de leakage |
| **Modeling** | Mixed Naive Bayes de 3 ramas + VotingClassifier y LogisticRegression por grupo posicional; GridSearchCV + threshold tuning |
| **Evaluation** | F1, ROC-AUC, Brier score vs. DummyClassifier; comparativa de variantes con/sin workload y NB vs. LR |

---

## Dataset

- **Fuente:** FBref (datos avanzados provistos por StatsBomb), recolectados en diciembre 2025 mediante el paquete [`soccerdata`](https://github.com/probberechts/soccerdata)
- **Cobertura:** Temporada 2024-25 (ene 2024 – may 2025)
- **Dimensiones raw:** 14 600 partidos-jugador × 44 variables
- **Dimensiones tras preprocesamiento:** 13 657 partidos-jugador × 34 variables (excluidos GK y posiciones sin señal)
- **Ligas:** La Liga (81.5 %), Copa del Rey (8.5 %), UCL (4.9 %), UEL/UECL, Supercopa
- **Variable objetivo:** `plus_60_mins` = 1 si `min ≥ 60`

> **Nota sobre disponibilidad de los datos:** A partir del 20 de enero de 2026, FBref eliminó todos sus datos avanzados (xG, SCA, passing progresivo, etc.) tras recibir una carta de terminación de StatsBomb alegando que su uso violaba el acuerdo de licencia. El dataset incluido en este repositorio fue recolectado antes de esa fecha y **ya no es reproducible** desde FBref. Para más contexto, ver el [comunicado oficial de Sports Reference](https://www.sports-reference.com/blog/2026/01/fbref-stathead-data-update/).

### Licencia de los datos

El dataset (`data/raw_player_match_stats.csv`) procede de FBref/StatsBomb y está sujeto a sus términos de uso originales (uso no comercial). **La licencia MIT de este repositorio aplica exclusivamente al código**; los datos no se redistribuyen bajo esos términos.

---

## Feature engineering

### Workload / fitness (ACWR)

Calculadas con ventanas temporales en calendario (sin leakage: `shift(1)` o `closed='left'`), agrupando por `(team, player)`:

| Feature | Descripción |
|---------|-------------|
| `minutes_ewma_7_days` | EWMA de minutos en los 7 días anteriores (carga aguda) |
| `minutes_ewma_28_days` | EWMA de minutos en los 28 días anteriores (carga crónica) |
| `workload_ratio` | ACWR = ewma_7d / ewma_28d (índice de fatiga) |
| `minutes_last_7_days` | Suma de minutos en los 7 días previos |
| `rest_days_last_7_days` | Días sin jugar en los últimos 7 |
| `days_since_last_game` | Días desde el último partido |

### Forma reciente (rolling averages)

Media móvil de los 5 últimos partidos (prefijo `avg_*_last_5`) para 17 métricas de rendimiento: toques, regates, tackles, intercepciones, faltas, fouled, crosses, carries progresivos, disparos, goles, asistencias, xG, npxG, xAG, SCA, GCA.

### Taxonomía de features para el modelo

| Grupo | Features | Preprocesado |
|-------|----------|--------------|
| `gaussian_features_full` (Modelo A) | Workload EWMAs + toques + SCA | StandardScaler → PCA(0.95) |
| `gaussian_features_perf` (Modelo B) | Edad + toques + SCA | StandardScaler |
| `skewed_features` | Carries, crosses, carries progresivos, regates, disparos | `log1p` → StandardScaler |
| `bernoulli_features` | Goles, asistencias, xG, npxG, xAG, GCA, tackles, intercepciones, faltas, fouled | `Binarizer(threshold=0)` |

---

## Arquitectura del modelo

Se entrenan **seis modelos** (3 variantes × 2 grupos posicionales: MID y FWD):

- **Modelo A** — NB Mixto con workload EWMAs en la rama Gaussiana + PCA
- **Modelo B** — NB Mixto solo métricas de rendimiento (sin EWMAs)
- **Modelo C** — `LogisticRegression` con `ColumnTransformer` (mismo feature set que Modelo B)

Los modelos NB (A y B) son un `VotingClassifier` (soft voting) con tres ramas especializadas:

```
branch_gauss  →  ColumnTransformer → StandardScaler → [PCA] → GaussianNB
branch_skew   →  ColumnTransformer → log1p          → StandardScaler → GaussianNB
branch_bin    →  ColumnTransformer → Binarizer       → BernoulliNB
```

El Modelo C aplica el mismo esquema de transformación por tipo de feature, pero usa `LogisticRegression` sobre la representación combinada en lugar de votar clasificadores independientes, capturando interacciones lineales que el supuesto de independencia condicional de Naive Bayes no modela.

**Entrenamiento:**
- Split temporal 70/30 (sin shuffle, para respetar la estructura temporal)
- `TimeSeriesSplit(n_splits=5)` + `GridSearchCV` (métrica: F1)
- Umbral de clasificación optimizado post-entrenamiento sobre la curva precision-recall del training set

---

## Resultados

| Grupo | Modelo | F1 | ROC-AUC | Brier | θ óptimo |
|-------|--------|----|---------|-------|----------|
| MID | Dummy (baseline) | 0.699 | — | — | — |
| MID | Modelo A (NB con workload) | 0.726 | 0.718 | 0.218 | 0.388 |
| MID | Modelo B (NB sin workload) | 0.701 | 0.695 | 0.227 | 0.101 |
| **MID** | **Modelo C (LR sin workload)** | **0.727** | **0.734** | **0.219** | **0.442** |
| FWD | Dummy (baseline) | 0.693 | — | — | — |
| FWD | Modelo A (NB con workload) | 0.728 | 0.736 | 0.208 | 0.344 |
| FWD | Modelo B (NB sin workload) | 0.726 | 0.737 | 0.211 | 0.242 |
| **FWD** | **Modelo C (LR sin workload)** | **0.731** | **0.745** | **0.208** | **0.378** |

### Conclusiones clave

1. **Delanteros (FWD):** resultado positivo y accionable. El Modelo C (LR) alcanza F1 = 0.731 (+3.8 pp sobre el Dummy) y AUC = 0.745. Los datos públicos sí capturan señal de titularidad en este grupo.
2. **Centrocampistas (MID):** señal real y útil. El Modelo C (LR) alcanza AUC = 0.734 y F1 = 0.727 (+2.8 pp sobre el Dummy). La señal existe pero es más débil que en FWD; el uso recomendado es como ranker de probabilidades, no como clasificador de umbral fijo.
3. **Workload (ACWR) → resultado matizado.** En NB, el Modelo A (con workload) supera al B (sin workload) en MID (F1 0.726 vs 0.701), pero el Modelo C (LR sin workload) supera a ambos. Las features de EWMA estabilizan el NB cuando el feature set gaussiano es escaso, pero la LR no tiene esa limitación. En FWD, workload no aporta diferencia significativa.
4. **Forma reciente → hipótesis confirmada.** Las medias móviles de rendimiento capturan señal discriminativa en ambos grupos posicionales, especialmente métricas de contribución ofensiva (xG, GCA, disparos).
5. **LR supera a NB → confirmado.** El Modelo C es el mejor clasificador en ambos grupos gracias a su capacidad de capturar interacciones lineales entre features.

### Limitaciones principales

- DEF excluido del modelado: el desequilibrio de clases (~75 % titulares) y la falta de correlación con las features limitan su viabilidad.
- El ACWR derivado de minutos públicos no captura la carga fisiológica real (sin GPS).
- Factores tácticos inobservables (rival, sistema, importancia del partido) establecen un techo de rendimiento.
- Umbral optimizado sobre train → posible sobreajuste del umbral; mejora pendiente: nested cross-validation.
- Solo una temporada de datos disponible tras la retirada de datos avanzados de FBref.

---

## Setup

### Requisitos

- Python 3.11 (gestionado con [pyenv](https://github.com/pyenv/pyenv))
- [Poetry](https://python-poetry.org/) ≥ 2.0

### Instalación

```bash
# 1. Clonar el repositorio
git clone <repo-url>
cd m4_actividad_individual

# 2. Instalar dependencias (crea .venv local automáticamente)
poetry install

# 3. Lanzar JupyterLab
poetry run jupyter lab
# o Jupyter Notebook clásico:
poetry run jupyter notebook tarea_individual_m4.ipynb
```

### Ejecución headless (re-ejecuta todas las celdas y guarda outputs)

```bash
poetry run jupyter nbconvert --to notebook --execute --inplace tarea_individual_m4.ipynb
```

### Añadir dependencias

```bash
poetry add <paquete>
```

### Estructura del proyecto

```
m4_actividad_individual/
├── tarea_individual_m4.ipynb   # Notebook principal (CRISP-DM completo)
├── data/
│   └── raw_player_match_stats.csv  # Dataset (14 600 filas × 44 cols)
├── pyproject.toml              # Dependencias del proyecto (Poetry)
├── poetry.lock                 # Versiones exactas pinadas
├── poetry.toml                 # Config local: virtualenvs.in-project = true
└── CLAUDE.md                   # Instrucciones para Claude Code
```

### Dependencias principales

| Paquete | Versión |
|---------|---------|
| pandas | ^2.3 |
| numpy | ^2.3 |
| scikit-learn | ^1.8 |
| matplotlib | ^3.10 |
| seaborn | ^0.13 |
| scipy | ^1.17 |
| jupyterlab | ^4.5 |
| notebook | ^7.5 |
| ipykernel | ^6.29 |

---

## Orden de ejecución del notebook

Las celdas deben ejecutarse de arriba a abajo (dependencias estrictas):

| Celdas | Contenido |
|--------|-----------|
| 01–02 | Business Understanding |
| 03–04 | Carga del dataset |
| 05–06 | Limpieza base (`clean_base_data`) |
| 07–08 | Feature engineering + pipeline completo → `df_model` |
| 09–18 | EDA (distribuciones, correlaciones, transformaciones) |
| 19–26 | Preparación del modelo (splits, feature sets) |
| 27–28 | Entrenamiento: GridSearchCV + threshold tuning (Dummy + Modelo A + Modelo B + Modelo C) |
| 29–31 | Evaluación: métricas, curvas ROC, calibración |
| 32 | Conclusiones y trabajo futuro |
