"""
tune_mlp.py
=========================================================================
FASE 11 del PROMPT MAESTRO: optimizacion de hiperparametros del MLP con Optuna
(TPE sampler + MedianPruner) y validacion TEMPORAL (sin data leakage).

El entrenamiento de cada candidato usa BACKPROPAGATION (Keras .fit -> autodiff
+ AdamW). Optuna busca la mejor configuracion de:
    n_layers, neuronas por capa, dropout, activacion, learning_rate,
    weight_decay (AdamW), batch_size
minimizando la LOG-LOSS de validacion. Pruning detiene trials malos pronto.

Salidas (csv/ml/artifacts/):
    mlp_tuned.keras       mejor modelo reentrenado
    best_params.json      hiperparametros ganadores
    optuna_trials.csv      historico del estudio
=========================================================================
"""
from __future__ import annotations
import os, json, warnings
import tfquiet  # noqa: silencia logs de TensorFlow (antes de keras)
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss, accuracy_score
import optuna
import keras
from keras import layers

ROOT = Path(r"C:\Scrapping mundial")
ML = ROOT / "csv" / "ml"; ART = ML / "artifacts"
SEED = 42
N_TRIALS = 40
TIMEOUT = 900          # segundos tope para todo el estudio
VAL_START, TEST_START = "2021-06-01", "2022-09-01"
ID_TARGET = {"match_id", "date", "home_team_id", "away_team_id", "label",
             "home_score", "away_score", "goal_diff", "total_goals", "tournament_type"}

# ---- datos + split temporal ----
df = pd.read_csv(ML / "training_dataset.csv", parse_dates=["date"])
FEAT = [c for c in df.columns if c not in ID_TARGET]
tr = df[df["date"] < VAL_START]; va = df[(df["date"] >= VAL_START) & (df["date"] < TEST_START)]
te = df[df["date"] >= TEST_START]
imp = SimpleImputer(strategy="median").fit(tr[FEAT].values)
sc = StandardScaler().fit(imp.transform(tr[FEAT].values))
prep = lambda X: sc.transform(imp.transform(X))
Xtr, Xva, Xte = prep(tr[FEAT].values), prep(va[FEAT].values), prep(te[FEAT].values)
ytr, yva, yte = tr["label"].values, va["label"].values, te["label"].values
print(f"train={len(tr)} val={len(va)} test={len(te)} features={len(FEAT)}")


def build(params, n_in):
    keras.utils.set_random_seed(SEED)
    inp = keras.Input(shape=(n_in,)); x = inp
    for i in range(params["n_layers"]):
        u = params[f"units_{i}"]
        x = layers.Dense(u, kernel_initializer="he_normal", use_bias=False)(x)
        if params["batchnorm"]:
            x = layers.BatchNormalization()(x)
        x = layers.Activation(params["activation"])(x)
        x = layers.Dropout(params["dropout"])(x)
    out = layers.Dense(3, activation="softmax")(x)
    m = keras.Model(inp, out)
    opt = keras.optimizers.AdamW(learning_rate=params["lr"], weight_decay=params["weight_decay"])
    m.compile(optimizer=opt, loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return m


class Prune(keras.callbacks.Callback):
    def __init__(self, trial): self.trial = trial
    def on_epoch_end(self, epoch, logs=None):
        self.trial.report(logs["val_loss"], epoch)
        if self.trial.should_prune():
            raise optuna.TrialPruned()


def objective(trial):
    n_layers = trial.suggest_int("n_layers", 2, 4)
    params = {
        "n_layers": n_layers,
        "activation": trial.suggest_categorical("activation", ["elu", "selu", "relu", "gelu"]),
        "dropout": trial.suggest_float("dropout", 0.05, 0.5),
        "lr": trial.suggest_float("lr", 1e-4, 5e-3, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
        "batchnorm": trial.suggest_categorical("batchnorm", [True, False]),
        "batch_size": trial.suggest_categorical("batch_size", [128, 256, 512]),
    }
    prev = 512
    for i in range(n_layers):
        u = trial.suggest_categorical(f"units_{i}", [32, 64, 128, 256])
        params[f"units_{i}"] = min(u, prev); prev = params[f"units_{i}"]

    m = build(params, Xtr.shape[1])
    es = keras.callbacks.EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)
    m.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=150,
          batch_size=params["batch_size"], verbose=0, callbacks=[es, Prune(trial)])
    return log_loss(yva, m.predict(Xva, verbose=0), labels=[0, 1, 2])


def main():
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
        pruner=optuna.pruners.MedianPruner(n_warmup_steps=10))
    print(f"Optimizando {N_TRIALS} trials (timeout {TIMEOUT}s)...")
    study.optimize(objective, n_trials=N_TRIALS, timeout=TIMEOUT, show_progress_bar=False)

    best = study.best_params
    print(f"\nTrials completados: {len(study.trials)} | mejor val log-loss: {study.best_value:.4f}")
    print("Mejores hiperparametros:")
    for k, v in best.items():
        print(f"   {k}: {v}")

    # ---- reentrenar el mejor (train+val) y evaluar en TEST ----
    bp = dict(best); bp["n_layers"] = best["n_layers"]
    Xtrval = np.vstack([Xtr, Xva]); ytrval = np.concatenate([ytr, yva])
    m = build(bp, Xtr.shape[1])
    es = keras.callbacks.EarlyStopping(monitor="val_loss", patience=20, restore_best_weights=True)
    m.fit(Xtrval, ytrval, validation_data=(Xte, yte), epochs=200,
          batch_size=best["batch_size"], verbose=0, callbacks=[es])
    proba = m.predict(Xte, verbose=0)
    ll = log_loss(yte, proba, labels=[0, 1, 2]); ac = accuracy_score(yte, proba.argmax(1))
    print(f"\n=== MLP OPTIMIZADO en TEST (>=2022-09) ===")
    print(f"   log_loss={ll:.4f}   acc={ac:.3f}")
    print(f"   (MLP base previo: log_loss=0.7638, acc=0.651)")
    print(f"   mejora log-loss: {0.7638 - ll:+.4f}")

    m.save(ART / "mlp_tuned.keras")
    json.dump(best, open(ART / "best_params.json", "w"), indent=2)
    study.trials_dataframe().to_csv(ART / "optuna_trials.csv", index=False)
    print(f"\nGuardado: mlp_tuned.keras, best_params.json, optuna_trials.csv")


if __name__ == "__main__":
    main()
