# Manual de instalación y uso — Predicción del Mundial 2026

Sistema de Machine Learning que predice partidos de fútbol internacional (1X2 +
marcador con factor de suerte) y simula el Mundial 2026 (probabilidad de campeón).
Este manual explica cómo dejarlo funcionando en un **equipo nuevo**, desde cero.

---

## 0. Qué obtendrás al final
- Modelo entrenado (deep ensemble de redes + gradient boosting) con intervalos 95%.
- Predicción de cualquier cruce: `python predict_match.py BRA ARG`
- Simulación del torneo: probabilidad de campeón por selección.
- Esquema de posiciones estilo FIFA: `ESQUEMA_MUNDIAL.md`

> ⚡ **Inicio rápido** (si copiaste la carpeta completa, modelo ya entrenado incluido):
> ```powershell
> cd "C:\Scrapping mundial"
> uv venv --python 3.12 .venv ; uv pip install -r requirements.txt
> .\.venv\Scripts\python.exe predict_match.py BRA ARG
> ```
> El resto del manual explica cada paso en detalle y cómo regenerar todo desde cero.

---

## 1. Requisitos del equipo

| Requisito | Detalle |
|---|---|
| **Sistema** | Windows 10/11 (probado). Linux/macOS funciona ajustando las rutas (ver §6). |
| **Python** | **3.12 OBLIGATORIO.** TensorFlow NO tiene versión para Python 3.13 ni 3.14. |
| **Disco** | ~3 GB (TensorFlow ≈ 1 GB + datos). |
| **Internet** | Necesario para: API oficial de FIFA y descarga de datos de Transfermarkt. |
| **Carpeta** | El proyecto debe vivir en **`C:\Scrapping mundial`** (las rutas están fijas; ver §6 para cambiarlo). |

> ⚠️ **Lo más importante:** usa Python 3.12. Si instalas con 3.13/3.14 verás el error
> `Could not find a version that satisfies the requirement tensorflow`.

---

## 2. Instalación paso a paso

### Paso 1 — Copiar el proyecto
Copia toda la carpeta del proyecto a `C:\Scrapping mundial`. La forma más simple es
copiar **todo** (≈ 110 MB). Si quieres copiar solo lo esencial, esto es lo que importa:

| Carpeta / archivo | ¿Copiar? | Por qué |
|---|---|---|
| Todos los `*.py`, `*.md`, `requirements.txt` | ✅ **Sí** | Es el código del proyecto. |
| `csv\ml\artifacts\` | ✅ **Sí (clave)** | **Modelo YA entrenado** (8 redes + HGB + Poisson). Con esto `predict_match.py` funciona sin reentrenar. |
| `csv\` (resto) | ✅ Sí | Datasets limpios listos para ML (Elo, StatsBomb, etc.). |
| `transfermarkt_history\raw\` | ✅ Sí (o re-descargar) | Valores de mercado. Se puede bajar de nuevo con `download_data.py`. |
| `statsbomb_data\`, `fifa_wc2026_data\`, `eloratings_data\` | ✅ Sí | Fuentes ya recolectadas; varias (FBref/SofaScore/Transfermarkt) están bloqueadas y **no se pueden re-scrapear** fácilmente. |
| `.venv\` | ❌ **No** | El entorno se recrea en el equipo nuevo (Paso 2). No es portable entre máquinas. |
| `__pycache__\` | ❌ No | Caché regenerable. |

> 💡 **No copies `.venv\`**: los entornos virtuales tienen rutas absolutas y no funcionan
> al moverlos. Siempre se recrea con `requirements.txt` en el Paso 2.

### Paso 2 — Instalar el entorno de Python

**Opción A — con `uv` (recomendada, instala Python 3.12 automáticamente):**
```powershell
# instalar uv (si no lo tienes)
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"

cd "C:\Scrapping mundial"
uv python install 3.12
uv venv --python 3.12 .venv
.\.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
```

**Opción B — con Python estándar (descarga 3.12 de python.org primero):**
```powershell
cd "C:\Scrapping mundial"
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Paso 3 — Descargar los datos externos (Transfermarkt)
```powershell
.\.venv\Scripts\python.exe download_data.py
.\.venv\Scripts\python.exe build_squad_value_history.py
```
(Si copiaste la carpeta completa con `transfermarkt_history\raw\` ya incluido, puedes
saltarte la descarga.)

### Paso 4 — Verificar que todo está bien
```powershell
.\.venv\Scripts\python.exe -c "import tensorflow, sklearn, pandas, optuna; print('OK', tensorflow.__version__)"
```
Debe imprimir `OK 2.21.0` (los avisos de TensorFlow ya están silenciados).

---

## 3. Ejecutar el sistema completo

```powershell
.\.venv\Scripts\python.exe run_all.py
```
Corre TODO el pipeline en orden (≈ 5-8 min): actualiza resultados FIFA → reconstruye
el dataset → entrena los modelos → simula el torneo → genera el esquema.

**Modo rápido** (sin reentrenar, solo refresca datos + simula + esquema, ≈ 30s):
```powershell
.\.venv\Scripts\python.exe run_all.py --skip-train
```

> Recuerda: reentrenar da el **mismo resultado** (semillas fijas). Solo conviene volver
> a correrlo cuando hay **nuevos partidos del Mundial** (FIFA publica resultados nuevos).

---

## 4. Usar el predictor (uso diario)

**Predecir un cruce concreto** (con intervalo de confianza 95% y factor de suerte):
```powershell
.\.venv\Scripts\python.exe predict_match.py BRA ARG
.\.venv\Scripts\python.exe predict_match.py FRA ESP --neutral
```
Usa códigos de selección ISO3 (BRA, ARG, FRA, ESP, USA, MEX...). Sin argumentos
muestra la validación + los próximos cruces del Mundial.

**Ver el esquema de posiciones / bracket:**
```powershell
.\.venv\Scripts\python.exe bracket_schema.py
```
También queda guardado en `ESQUEMA_MUNDIAL.md`.

**Simular el torneo (prob. de campeón):**
```powershell
.\.venv\Scripts\python.exe simulate_tournament.py
```

---

## 5. Qué hace cada script (referencia)

| Script | Función |
|---|---|
| `collect_fifa_wc2026.py` | Trae resultados del Mundial desde la API oficial de FIFA. |
| `download_data.py` | Descarga valores históricos de Transfermarkt. |
| `build_squad_value_history.py` | Calcula el valor de plantel por selección y mes. |
| `build_training_dataset.py` | Arma el dataset de entrenamiento (sin fuga temporal). |
| `train_models.py` | Entrena baseline, HGB, MLP y el modelo de goles (Poisson). |
| `train_ensemble.py` | **Deep ensemble** de 8 redes (modelo de producción + IC 95%). |
| `predict_match.py` | Predice un partido (1X2 + marcador + suerte + IC 95%). |
| `simulate_tournament.py` | Monte Carlo del bracket → probabilidad de campeón. |
| `bracket_schema.py` | Esquema de posiciones estilo FIFA. |
| `run_all.py` | Ejecuta todo el pipeline en orden. |
| `evaluate_system.py` | Métricas de calidad (log-loss, calibración, robustez). |

---

## 6. Solución de problemas

| Síntoma | Causa y solución |
|---|---|
| `Could not find a version that satisfies the requirement tensorflow` | Estás usando Python 3.13/3.14. Crea el venv con **3.12** (§2). |
| `FileNotFoundError` con rutas `C:\Scrapping mundial\...` | El proyecto no está en esa ruta. Muévelo ahí, o edita la línea `ROOT = Path(r"C:\Scrapping mundial")` al inicio de cada script. |
| `No module named pip` al usar el venv de uv | Usa `uv pip install ...` (uv no instala pip). O activa el venv. |
| Paso 1 de `run_all.py` falla (FIFA) | Suele ser timeout de red; `run_all.py` lo marca como aviso y continúa. Reintenta más tarde. |
| `dtype='string' ...` en Keras | Bug conocido: en Keras 3 el 3er argumento de `compile()` es `loss_weights`. Usar `metrics=` con nombre (ya corregido en el código). |
| Avisos de oneDNN / GPU en pantalla | Inofensivos; ya silenciados por `tfquiet.py`. TensorFlow corre en CPU (normal en Windows). |

---

## 7. Notas técnicas
- **Sin GPU:** en Windows TensorFlow ≥2.11 solo usa CPU. Es suficiente (la red es pequeña).
- **Reproducibilidad:** semillas fijas → resultados idénticos entre corridas.
- **Datos:** todo proviene de fuentes reales (eloratings, FIFA, Transfermarkt). No hay
  datos inventados; los features derivados (Elo, forma, valor) se calculan sin fuga temporal.
- Documentación de decisiones de modelado: `INFORME_JUSTIFICACION.md`.
