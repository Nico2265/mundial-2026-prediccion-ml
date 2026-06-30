"""
train_models.py
=========================================================================
Entrena y compara modelos 1X2 (0=local,1=empate,2=visita) sobre
csv/ml/training_dataset.csv, siguiendo Geron Cap. 2/10/11 y el PROMPT MAESTRO.

Modelos:
  - Baseline prior (siempre la clase mayoritaria)               -> piso de log-loss
  - LogisticRegression(elo_diff)                                -> baseline fuerte simple
  - HistGradientBoostingClassifier (sklearn, ~LightGBM)         -> benchmark Fase 14
  - MLP Keras (128-64-32, He init, ELU, BatchNorm, Dropout,
               Nadam, EarlyStopping, softmax(3))                -> Fase 3-13

Validacion: split TEMPORAL (sin leakage) + TimeSeriesSplit para CV.
Metricas: log-loss (primaria, para Monte Carlo), Brier multiclase, accuracy.
Calibracion: isotonic/sigmoid sobre el mejor modelo (probabilidades fiables).

Artefactos (csv/ml/artifacts/):
  scaler.pkl, imputer.pkl, feature_cols.json
  hgb.pkl, mlp.keras, calibrated.pkl
  poisson_home.pkl, poisson_away.pkl        (modelo de goles para el factor suerte)
  team_state.json                            (estado actual de cada seleccion)
  metrics_report.txt
=========================================================================
"""
from __future__ import annotations
import json, pickle, warnings
from pathlib import Path
from collections import deque, defaultdict
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
import os
import tfquiet  # noqa: silencia logs de TensorFlow (antes de keras)

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, PoissonRegressor
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import log_loss, accuracy_score
from sklearn.isotonic import IsotonicRegression

ROOT = Path(r"C:\Scrapping mundial")
ML = ROOT / "csv" / "ml"
ART = ML / "artifacts"; ART.mkdir(parents=True, exist_ok=True)
SEED = 42
np.random.seed(SEED)

ID_TARGET = {"match_id", "date", "home_team_id", "away_team_id", "label",
             "home_score", "away_score", "goal_diff", "total_goals", "tournament_type"}

# splits temporales (sin leakage): train < 2021-06 | val [2021-06,2022-09) | test >= 2022-09
VAL_START, TEST_START = "2021-06-01", "2022-09-01"


def multiclass_brier(y, proba):
    oh = np.zeros_like(proba); oh[np.arange(len(y)), y] = 1.0
    return float(np.mean(np.sum((proba - oh) ** 2, axis=1)))


def report(name, y, proba, lines):
    ll = log_loss(y, proba, labels=[0, 1, 2])
    br = multiclass_brier(y, proba)
    ac = accuracy_score(y, proba.argmax(1))
    s = f"{name:28} log_loss={ll:.4f}  brier={br:.4f}  acc={ac:.3f}"
    print(s); lines.append(s)
    return ll


def main():
    df = pd.read_csv(ML / "training_dataset.csv", parse_dates=["date"])
    feat_cols = [c for c in df.columns if c not in ID_TARGET]
    print(f"filas={len(df)}  features={len(feat_cols)}")

    tr = df[df["date"] < VAL_START]
    va = df[(df["date"] >= VAL_START) & (df["date"] < TEST_START)]
    te = df[df["date"] >= TEST_START]
    print(f"train={len(tr)}  val={len(va)}  test={len(te)}  "
          f"(test: {te['date'].min().date()} -> {te['date'].max().date()})")

    Xtr, Xva, Xte = tr[feat_cols].values, va[feat_cols].values, te[feat_cols].values
    ytr, yva, yte = tr["label"].values, va["label"].values, te["label"].values

    imp = SimpleImputer(strategy="median").fit(Xtr)
    sc = StandardScaler().fit(imp.transform(Xtr))
    def prep(X): return sc.transform(imp.transform(X))
    Xtr_s, Xva_s, Xte_s = prep(Xtr), prep(Xva), prep(Xte)

    lines = []
    lines.append("=== EVALUACION EN TEST (>= 2022-09, incluye Mundial 2022 y 2026) ===")

    # ---- Baselines ----
    prior = np.bincount(ytr, minlength=3) / len(ytr)
    report("baseline_prior", yte, np.tile(prior, (len(yte), 1)), lines)

    elo_idx = feat_cols.index("elo_diff")
    lr = LogisticRegression(max_iter=1000).fit(Xtr_s[:, [elo_idx]], ytr)
    report("logreg_elo_diff", yte, lr.predict_proba(Xte_s[:, [elo_idx]]), lines)

    # ---- HistGradientBoosting (benchmark) sobre datos crudos imputados ----
    hgb = HistGradientBoostingClassifier(
        learning_rate=0.05, max_iter=600, max_leaf_nodes=31,
        l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
        random_state=SEED).fit(imp.transform(Xtr), ytr)
    ll_hgb = report("hist_grad_boosting", yte, hgb.predict_proba(imp.transform(Xte)), lines)

    # ---- MLP Keras (Geron Cap. 10-11) ----
    import keras
    from keras import layers
    keras.utils.set_random_seed(SEED)

    def build_mlp(n_in, units=(128, 64, 32), dropout=0.30):
        inp = keras.Input(shape=(n_in,))
        x = inp
        for u in units:
            x = layers.Dense(u, kernel_initializer="he_normal", use_bias=False)(x)
            x = layers.BatchNormalization()(x)
            x = layers.Activation("elu")(x)
            x = layers.Dropout(dropout)(x)
        out = layers.Dense(3, activation="softmax")(x)
        m = keras.Model(inp, out)
        m.compile(optimizer=keras.optimizers.Nadam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        return m

    mlp = build_mlp(Xtr_s.shape[1])
    cbs = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=25,
                                         restore_best_weights=True),
           keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                             patience=10, min_lr=1e-5)]
    mlp.fit(Xtr_s, ytr, validation_data=(Xva_s, yva), epochs=300,
            batch_size=256, callbacks=cbs, verbose=0)
    ll_mlp = report("mlp_keras_128_64_32", yte, mlp.predict(Xte_s, verbose=0), lines)

    # ---- CV TimeSeriesSplit (log-loss) sobre el mejor del benchmark ----
    tss = TimeSeriesSplit(n_splits=5)
    Xall = imp.transform(df[feat_cols].values); yall = df["label"].values
    cv = []
    for tri, tei in tss.split(Xall):
        mdl = HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=400, l2_regularization=1.0,
            random_state=SEED).fit(Xall[tri], yall[tri])
        cv.append(log_loss(yall[tei], mdl.predict_proba(Xall[tei]), labels=[0, 1, 2]))
    lines.append(f"\nHGB TimeSeriesSplit CV log_loss = {np.mean(cv):.4f} +/- {np.std(cv):.4f}")
    print(lines[-1])

    # ---- Calibracion del mejor modelo (isotonic por clase, sobre val) ----
    best_name, best_model, best_kind = ("hist_grad_boosting", hgb, "sk") if ll_hgb <= ll_mlp \
        else ("mlp_keras", mlp, "keras")
    proba_va = hgb.predict_proba(imp.transform(Xva)) if best_kind == "sk" else mlp.predict(Xva_s, verbose=0)
    proba_te = hgb.predict_proba(imp.transform(Xte)) if best_kind == "sk" else mlp.predict(Xte_s, verbose=0)
    isos = []
    for k in range(3):
        iso = IsotonicRegression(out_of_bounds="clip").fit((proba_va[:, k]), (yva == k).astype(float))
        isos.append(iso)
    cal = np.column_stack([isos[k].transform(proba_te[:, k]) for k in range(3)])
    cal = cal / cal.sum(1, keepdims=True)
    lines.append(f"\nMejor modelo: {best_name}")
    report(f"{best_name}+calibrado", yte, cal, lines)

    # ---- ANCLA DE REALISMO PARA EL FACTOR DE SUERTE ----
    # Tasa real con que el FAVORITO del modelo (mayor prob) realmente gana en test.
    fav = proba_te.argmax(1)
    fav_hit = float(np.mean(fav == yte))
    # con que frecuencia gana el equipo con mayor Elo (sorpresas):
    elo_diff_te = te["elo_diff"].values
    fav_elo = np.where(elo_diff_te > 0, 0, 2)
    elo_fav_hit = float(np.mean(fav_elo == yte))
    lines.append("\n=== ANCLA DE REALISMO (factor de suerte) ===")
    lines.append(f"acierto del favorito del modelo (test) = {fav_hit:.3f}  "
                 f"=> 'suerte/sorpresa' = {1-fav_hit:.3f}")
    lines.append(f"acierto del favorito por Elo           = {elo_fav_hit:.3f}  "
                 f"=> sorpresa = {1-elo_fav_hit:.3f}")
    print("\n".join(lines[-3:]))

    # ---- Modelo de GOLES Poisson (para simular suerte por marcador) ----
    # objetivo: home_score y away_score; features = mismas columnas
    # IMPORTANTE: Poisson necesita features ESCALADAS para converger (si no, colapsa a la media)
    pois_h = PoissonRegressor(alpha=1e-3, max_iter=5000).fit(Xtr_s, tr["home_score"].values)
    pois_a = PoissonRegressor(alpha=1e-3, max_iter=5000).fit(Xtr_s, tr["away_score"].values)
    # chequeo: media y DISPERSION de goles predicha vs real en test
    lam_h = pois_h.predict(Xte_s); lam_a = pois_a.predict(Xte_s)
    lines.append(f"Poisson lambda_home rango=[{lam_h.min():.2f},{lam_h.max():.2f}] "
                 f"lambda_away rango=[{lam_a.min():.2f},{lam_a.max():.2f}] (deben variar por equipo)")
    lines.append(f"\nPoisson goles  pred_home={lam_h.mean():.2f} real={te['home_score'].mean():.2f} | "
                 f"pred_away={lam_a.mean():.2f} real={te['away_score'].mean():.2f}")
    print(lines[-1])

    # ---- guardar artefactos ----
    pickle.dump(imp, open(ART / "imputer.pkl", "wb"))
    pickle.dump(sc, open(ART / "scaler.pkl", "wb"))
    pickle.dump(hgb, open(ART / "hgb.pkl", "wb"))
    pickle.dump(isos, open(ART / "calibrators.pkl", "wb"))
    pickle.dump(pois_h, open(ART / "poisson_home.pkl", "wb"))
    pickle.dump(pois_a, open(ART / "poisson_away.pkl", "wb"))
    mlp.save(ART / "mlp.keras")
    json.dump(feat_cols, open(ART / "feature_cols.json", "w"))
    json.dump({"best_model": best_name, "fav_hit_rate": fav_hit,
               "elo_fav_hit": elo_fav_hit, "VAL_START": VAL_START, "TEST_START": TEST_START},
              open(ART / "meta.json", "w"), indent=2)
    (ART / "metrics_report.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nArtefactos guardados en {ART}")


if __name__ == "__main__":
    main()
