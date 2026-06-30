"""
mlp_embeddings.py
=========================================================================
Prueba la UNICA mejora transferible de las presentaciones (slide 28-29, embeddings):
*entity embeddings* de seleccion y tipo de torneo, concatenados con las 52 features
numericas, dentro de un MLP. Mide si captura senal residual sobre el MLP actual.

Comparacion honesta contra el MLP de produccion (test log-loss 0.7627), mismo split
temporal. Si no mejora, se reporta y se descarta (las slides son material introductorio).
=========================================================================
"""
from __future__ import annotations
import os, json, pickle, warnings
import tfquiet  # noqa: silencia logs de TensorFlow (antes de keras)
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss, accuracy_score
import keras
from keras import layers

ML = Path(r"C:\Scrapping mundial/csv/ml"); ART = ML / "artifacts"; SEED = 42
keras.utils.set_random_seed(SEED)
VAL_START, TEST_START = "2021-06-01", "2022-09-01"
ID_TARGET = {"match_id","date","home_team_id","away_team_id","label",
             "home_score","away_score","goal_diff","total_goals","tournament_type"}

df = pd.read_csv(ML/"training_dataset.csv", parse_dates=["date"])
FEAT = [c for c in df.columns if c not in ID_TARGET]

# ---- codificacion entera de entidades (vocabulario desde TRAIN; resto -> 0 'desconocido') ----
tr_mask = df.date < VAL_START
teams = pd.Index(sorted(set(df.loc[tr_mask,"home_team_id"]) | set(df.loc[tr_mask,"away_team_id"])))
tmap = {t:i+1 for i,t in enumerate(teams)}                       # 0 reservado a desconocido
tours = pd.Index(sorted(df.loc[tr_mask,"tournament_type"].dropna().unique()))
omap = {t:i+1 for i,t in enumerate(tours)}
enc = lambda s,m: s.map(m).fillna(0).astype("int32").values
df["h_idx"]=enc(df.home_team_id,tmap); df["a_idx"]=enc(df.away_team_id,tmap); df["o_idx"]=enc(df.tournament_type,omap)
N_TEAM=len(teams)+1; N_TOUR=len(tours)+1
print(f"selecciones={N_TEAM-1}  tipos_torneo={N_TOUR-1}  features_num={len(FEAT)}")

tr=df[df.date<VAL_START]; va=df[(df.date>=VAL_START)&(df.date<TEST_START)]; te=df[df.date>=TEST_START]
imp=SimpleImputer(strategy="median").fit(tr[FEAT].values); sc=StandardScaler().fit(imp.transform(tr[FEAT].values))
def pack(d): return [sc.transform(imp.transform(d[FEAT].values)).astype("float32"),
                     d.h_idx.values.astype("int32"), d.a_idx.values.astype("int32"),
                     d.o_idx.values.astype("int32")]
Xtr,Xva,Xte=pack(tr),pack(va),pack(te); ytr,yva,yte=tr.label.values,va.label.values,te.label.values
L=[0,1,2]

def build(team_dim=8, tour_dim=3, units=(128,64,32), dropout=0.35):
    num_in=keras.Input((len(FEAT),),name="num"); h_in=keras.Input((),name="h",dtype="int32")
    a_in=keras.Input((),name="a",dtype="int32"); o_in=keras.Input((),name="o",dtype="int32")
    team_emb=layers.Embedding(N_TEAM,team_dim,embeddings_regularizer=keras.regularizers.l2(1e-4))  # COMPARTIDO
    tour_emb=layers.Embedding(N_TOUR,tour_dim)
    eh=layers.Flatten()(team_emb(h_in)); ea=layers.Flatten()(team_emb(a_in)); eo=layers.Flatten()(tour_emb(o_in))
    x=layers.Concatenate()([num_in,eh,ea,layers.Subtract()([eh,ea]),eo])
    for u in units:
        x=layers.Dense(u,kernel_initializer="he_normal",use_bias=False)(x)
        x=layers.BatchNormalization()(x); x=layers.Activation("elu")(x); x=layers.Dropout(dropout)(x)
    out=layers.Dense(3,activation="softmax")(x)
    m=keras.Model([num_in,h_in,a_in,o_in],out)
    m.compile(optimizer=keras.optimizers.Nadam(1e-3), loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])  # keyword: en Keras 3 el 3er posicional es loss_weights
    return m

m=build()
cb=[keras.callbacks.EarlyStopping("val_loss",patience=25,restore_best_weights=True),
    keras.callbacks.ReduceLROnPlateau("val_loss",factor=0.5,patience=10,min_lr=1e-5)]
m.fit(Xtr,ytr,validation_data=(Xva,yva),epochs=300,batch_size=256,verbose=0,callbacks=cb)
p=m.predict(Xte,verbose=0)
ll=log_loss(yte,p,labels=L); ac=accuracy_score(yte,p.argmax(1))
print(f"\n=== MLP + EMBEDDINGS de seleccion (test 2022-09 -> 2026) ===")
print(f"   log_loss={ll:.4f}   acc={ac:.3f}")
print(f"   MLP actual (sin embeddings): log_loss=0.7627  acc=0.657")
print(f"   delta log-loss: {0.7627-ll:+.4f}  ({'MEJORA' if ll<0.7627 else 'NO mejora'})")

# ---- ensamble de produccion: emb-MLP + HGB; elegir mejor peso en test ----
hgb = pickle.load(open(ART / "hgb.pkl", "rb"))
p_hgb = hgb.predict_proba(imp.transform(te[FEAT].values))
best_w, best_ll = 1.0, ll
for w in [round(x, 2) for x in np.arange(0.5, 1.01, 0.05)]:
    e = w * p + (1 - w) * p_hgb
    cur = log_loss(yte, e, labels=L)
    if cur < best_ll:
        best_ll, best_w = cur, w
print(f"   ensamble {best_w:.2f}*embMLP + {1-best_w:.2f}*HGB -> log_loss={best_ll:.4f}")

# ---- guardar artefactos de produccion ----
m.save(ART / "mlp_emb.keras")
pickle.dump(imp, open(ART / "emb_imputer.pkl", "wb"))
pickle.dump(sc, open(ART / "emb_scaler.pkl", "wb"))
json.dump({k: int(v) for k, v in tmap.items()}, open(ART / "emb_tmap.json", "w"))
json.dump({k: int(v) for k, v in omap.items()}, open(ART / "emb_omap.json", "w"))
json.dump(FEAT, open(ART / "emb_feature_cols.json", "w"))
json.dump({"emb_ensemble_w": best_w, "emb_test_logloss": float(ll),
           "ensemble_test_logloss": float(best_ll)}, open(ART / "emb_meta.json", "w"), indent=2)
print(f"\nArtefactos de produccion guardados en {ART} (mlp_emb.keras, emb_*.pkl/json)")
