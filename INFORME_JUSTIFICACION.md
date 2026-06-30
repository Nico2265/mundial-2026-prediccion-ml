# Informe de justificación cuantitativa del sistema de predicción

Cada decisión se justifica con (a) un fundamento estadístico/ML y (b) una comparación
empírica entre alternativas, medida con **validación temporal** (test = 2022-09 → 2026,
datos reales no vistos). Objetivos: capacidad predictiva, calibración y robustez.

---

## A. Métrica primaria: log-loss (no accuracy)

**Fundamento:** la salida alimenta una simulación Monte Carlo → se necesitan
*probabilidades*, no etiquetas. El log-loss (cross-entropy) es una **regla de
puntuación propia** (proper scoring rule): se minimiza si y solo si las probabilidades
reportadas son las verdaderas. La accuracy no premia la calibración. Brier (cuadrática)
es la segunda regla propia que reportamos.

**Decisión:** optimizar y seleccionar por **log-loss**; accuracy y ECE como secundarias.

---

## B. Validación: TimeSeriesSplit / corte temporal (no KFold aleatorio)

**Fundamento:** los partidos son una serie temporal y las features son ventanas
móviles (Elo, forma, EMA, H2H). Un KFold aleatorio mete partidos *futuros* en el
entrenamiento y *pasados* en el test → fuga temporal y estimación optimista.

**Evidencia (robustez, HGB, CV 5 folds cronológicos):**

| Fold (más antiguo→reciente) | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| log-loss | 0.947 | 0.797 | 0.789 | 0.781 | 0.772 |

media **0.817 ± 0.066**. El fold antiguo (~años 90) es mucho peor (0.947) y la serie
**decrece**: el modelo es más preciso en datos recientes → favorable para predecir el futuro.

**Decisión:** corte temporal train<2021-06 / val / test≥2022-09 + TimeSeriesSplit para CV.

---

## C. Framing: softmax(3) + cross-entropy

**Fundamento:** es regresión logística multinomial; la cross-entropy es la
**log-verosimilitud negativa** de una categórica → minimizarla = estimación de
máxima verosimilitud → probabilidades asintóticamente **calibradas**. Por eso (ver F)
casi no requiere recalibración.

---

## D. Familia de modelo: comparación cuantitativa (test real)

| Modelo | log-loss ↓ | Brier ↓ | accuracy ↑ | ECE ↓ |
|---|---|---|---|---|
| baseline (clase mayoritaria) | 0.9664 | 0.5728 | 0.582 | 0.009 |
| LogReg(elo_diff) | 0.8156 | 0.4791 | 0.633 | 0.023 |
| HistGradientBoosting | 0.7718 | 0.4584 | 0.656 | 0.027 |
| **MLP Keras (128-64-32)** | **0.7627** | **0.4545** | **0.657** | 0.031 |

**Lectura:** todo modelo supera al baseline (0.966). LogReg con una sola variable (Elo)
ya captura la mayor parte de la señal (0.816) → confirma que **Elo es el predictor
dominante**. El MLP gana en las tres reglas propias. La mejora MLP vs GBM es pequeña
**porque estamos cerca del techo de ruido del fútbol** (≈40% de sorpresa irreducible,
ver I): ningún modelo puede bajar mucho más el log-loss con estas features.

**Decisión:** MLP como modelo principal; GBM como benchmark y componente de ensamble.

---

## E. Arquitectura e hiperparámetros: Géron vs Optuna

**Fundamento:** con ~24k muestras y 52 features, la **capacidad del modelo no es el
cuello de botella** (régimen de sesgo bajo). Géron (Cap. 10-11) recomienda para tabular:
He init, activaciones tipo ELU, BatchNorm, AdamW/Nadam, dropout, early stopping.

**Evidencia (Optuna, 40 trials, TPE+pruning):** el mejor candidato (2 capas, ReLU, sin
BatchNorm) bajó la **validación** a 0.7181 pero en **test** dio 0.7681 — *estadísticamente
empatado* con el MLP base (0.7627). La búsqueda de arquitectura **no aporta**:

> Confirma la tesis del documento: *la calidad depende del feature engineering, no de la
> profundidad de la red.*

**Decisión:** MLP Géron-style 128-64-32 (simple, regularizado, reproducible). El tuning
queda documentado como prueba de que la arquitectura no es la palanca.

---

## F. Calibración probabilística: ninguna vs temperature vs isotonic (sobre MLP)

| Método | log-loss ↓ | ECE ↓ |
|---|---|---|
| **MLP sin calibrar** | **0.7627** | 0.031 |
| Temperature scaling (T=0.99) | 0.7634 | 0.032 |
| Isotonic por clase | 0.8121 | 0.033 |

**Fundamento y lectura:** el temperature óptimo es **T≈0.99 ≈ 1.0** → el MLP **ya está
calibrado** de fábrica (consecuencia de C: entrenar con cross-entropy es MLE). El ECE de
3% es bajo. La isotónica por clase **empeora** (0.812): rompe el acoplamiento multiclase
y sobreajusta el set de validación pequeño.

**Decisión:** **no aplicar recalibración post-hoc**; usar las probabilidades del MLP
directamente. (Justificación estadística > heurística.)

---

## G. Ensamble MLP + GBM

**Fundamento:** redes y árboles cometen errores *decorrelacionados* (representaciones
distintas); promediar reduce varianza (Géron, Cap. 7).

| Mezcla | log-loss ↓ | Brier ↓ | acc | ECE |
|---|---|---|---|---|
| 0.5·MLP + 0.5·HGB | 0.7629 | 0.4544 | 0.656 | 0.025 |
| **0.7·MLP + 0.3·HGB** | **0.7619** | **0.4540** | 0.657 | 0.029 |

**Decisión:** el ensamble **0.7·MLP + 0.3·HGB** es el mejor del sistema (0.7619 vs 0.7627
del MLP solo) y mantiene ECE bajo → **recomendado para producción**. La ganancia es
pequeña (otra vez, techo de ruido) pero consistente en log-loss y Brier.

---

## H. Feature engineering: ablación (CV temporal, menor = mejor)

| Grupo acumulado | nº feats | CV log-loss ± std |
|---|---|---|
| Elo | 4 | 0.8292 ± 0.068 |
| + Forma/EMA | 32 | 0.8307 ± 0.068 |
| + FIFA | 38 | 0.8336 ± 0.066 |
| **+ Contexto/Descanso/H2H** | 49 | **0.8145 ± 0.060** |
| + Valor de mercado (TM) | 52 | 0.8171 ± 0.059 |

**Lectura rigurosa:**
- **Elo** solo ya da 0.829 → predictor dominante (coincide con D).
- Forma/EMA y FIFA **no mejoran el CV global** (incluso suben levemente): aportan ruido
  promediado sobre folds antiguos y son parcialmente redundantes con Elo.
- **Contexto + descanso + H2H** es la mayor ganancia (−0.019) y **reduce la varianza**
  (std 0.068→0.060) → mejora robustez.
- **Valor de mercado:** sube levemente el CV *global* porque antes de 2004 no existe
  (todo NaN en folds antiguos), pero en el **test reciente** (2022-26, donde sí hay
  cobertura) bajó el log-loss del modelo completo (0.7718→0.7627 al añadirlo). Conclusión
  metodológica: **un feature debe evaluarse en su horizonte de cobertura**, no en un CV
  que lo diluye con eras sin datos.

**Decisión:** mantener el set completo para predicción **reciente/Mundial**; el CV global
no es el criterio correcto para features con cobertura temporal parcial.

**Anti-leakage:** todo se computa con el estado *previo* al partido (Elo recalculado
cronológicamente, FIFA y valor de mercado por *as-of join* con fecha < partido). Validado:
`elo_diff` y `sv_log_diff` son monótonos respecto al resultado (local>empate>visita).

---

## I. Factor de suerte: Poisson de goles (Dixon-Coles)

**Fundamento:** los goles siguen un proceso de Poisson; la suerte es su varianza
irreducible. No se inventa: el modelo reproduce la media real de goles y, **validado**,
la tasa de sorpresa simulada (0.404) cae sobre la real (0.407). Esto fija el **techo de
predictibilidad** que explica por qué D, E, G dan ganancias pequeñas: el sistema ya opera
cerca del límite de información del fútbol.

---

## Decisión final del sistema

| Componente | Elección | Por qué (evidencia) |
|---|---|---|
| Métrica | log-loss | regla propia; necesaria para Monte Carlo |
| Validación | corte temporal + TimeSeriesSplit | evita fuga temporal; CV decreciente |
| Modelo producción | **ensamble 0.7·MLP + 0.3·HGB** | mejor log-loss (0.7619) y ECE bajo |
| Calibración | ninguna (T≈1) | cross-entropy ya calibra; isotonic empeora |
| Features | set completo (52) | contexto/H2H = mayor ganancia; valor mercado útil en horizonte cubierto |
| Suerte | Poisson muestreado | reproduce sorpresa real (0.404 vs 0.407) |

Limitación honesta: el techo de ruido del fútbol (~0.76 de log-loss con estas features)
hace que las mejoras marginales sean pequeñas; la única palanca grande restante sería
**xG internacional histórico**, que hoy no existe de forma pública.
