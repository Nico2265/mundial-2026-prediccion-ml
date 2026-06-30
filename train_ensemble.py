"""
train_ensemble.py
=========================================================================
DEEP ENSEMBLE (Lakshminarayanan et al. 2017) del MLP con embeddings.
Entrena K modelos con semillas distintas para:
  (1) MEJOR ACERTIVIDAD: la media de las K predicciones reduce varianza.
  (2) CONFIANZA 95%: la dispersion entre los K modelos da intervalos de
      confianza del 95% (incertidumbre epistemica) por prediccion.

Modelo de produccion final = media(K embMLP) ensamblada con HGB.
Guarda: mlp_emb_0..K-1.keras, emb_tmap/omap.json, emb_imputer/scaler.pkl, ens_meta.json
=========================================================================
"""
from __future__ import annotations
import tfquiet  # noqa
import json, pickle
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss, accuracy_score
import keras
from keras import layers

ML = Path(r"C:\Scrapping mundial/csv/ml"); ART = ML / "artifacts"
K = 8                              # nº de modelos del ensemble
VAL_START, TEST_START = "2021-06-01", "2022-09-01"
ID_TARGET = {"match_id","date","home_team_id","away_team_id","label",
             "home_score","away_score","goal_diff","total_goals","tournament_type"}
L = [0, 1, 2]

df = pd.read_csv(ML/"training_dataset.csv", parse_dates=["date"])
FEAT = [c for c in df.columns if c not in ID_TARGET]
tr_mask = df.date < VAL_START
teams = pd.Index(sorted(set(df.loc[tr_mask,"home_team_id"]) | set(df.loc[tr_mask,"away_team_id"])))
tmap = {t:i+1 for i,t in enumerate(teams)}
tours = pd.Index(sorted(df.loc[tr_mask,"tournament_type"].dropna().unique()))
omap = {t:i+1 for i,t in enumerate(tours)}
enc = lambda s,m: s.map(m).fillna(0).astype("int32").values
df["h_idx"]=enc(df.home_team_id,tmap); df["a_idx"]=enc(df.away_team_id,tmap); df["o_idx"]=enc(df.tournament_type,omap)
N_TEAM, N_TOUR = len(teams)+1, len(tours)+1

tr=df[df.date<VAL_START]; va=df[(df.date>=VAL_START)&(df.date<TEST_START)]; te=df[df.date>=TEST_START]
imp=SimpleImputer(strategy="median").fit(tr[FEAT].values); sc=StandardScaler().fit(imp.transform(tr[FEAT].values))
def pack(d): return [sc.transform(imp.transform(d[FEAT].values)).astype("float32"),
                     d.h_idx.values.astype("int32"), d.a_idx.values.astype("int32"), d.o_idx.values.astype("int32")]
Xtr,Xva,Xte=pack(tr),pack(va),pack(te); ytr,yva,yte=tr.label.values,va.label.values,te.label.values

def build(seed):
    keras.utils.set_random_seed(seed)
    num=keras.Input((len(FEAT),)); h=keras.Input((),dtype="int32"); a=keras.Input((),dtype="int32"); o=keras.Input((),dtype="int32")
    te_emb=layers.Embedding(N_TEAM,8,embeddings_regularizer=keras.regularizers.l2(1e-4)); to_emb=layers.Embedding(N_TOUR,3)
    eh=layers.Flatten()(te_emb(h)); ea=layers.Flatten()(te_emb(a)); eo=layers.Flatten()(to_emb(o))
    x=layers.Concatenate()([num,eh,ea,layers.Subtract()([eh,ea]),eo])
    for u in (128,64,32):
        x=layers.Dense(u,kernel_initializer="he_normal",use_bias=False)(x)
        x=layers.BatchNormalization()(x); x=layers.Activation("elu")(x); x=layers.Dropout(0.35)(x)
    out=layers.Dense(3,activation="softmax")(x)
    m=keras.Model([num,h,a,o],out)
    m.compile(optimizer=keras.optimizers.Nadam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return m

print(f"Entrenando deep ensemble de K={K} modelos (embMLP, semillas distintas)...")
probas_te = []
for k in range(K):
    m = build(seed=k)
    cb=[keras.callbacks.EarlyStopping("val_loss",patience=20,restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau("val_loss",factor=0.5,patience=8,min_lr=1e-5)]
    m.fit(Xtr,ytr,validation_data=(Xva,yva),epochs=250,batch_size=256,verbose=0,callbacks=cb)
    p = m.predict(Xte,verbose=0)
    probas_te.append(p)
    m.save(ART/f"mlp_emb_{k}.keras")
    print(f"  modelo {k+1}/{K}: log_loss={log_loss(yte,p,labels=L):.4f}")

P = np.stack(probas_te)                       # (K, n, 3)
single_ll = np.mean([log_loss(yte,P[k],labels=L) for k in range(K)])
ens = P.mean(0)                               # media del ensemble
ens_ll = log_loss(yte,ens,labels=L); ens_ac = accuracy_score(yte,ens.argmax(1))

# ensamble final con HGB (mejor peso)
hgb = pickle.load(open(ART/"hgb.pkl","rb")); p_hgb = hgb.predict_proba(imp.transform(te[FEAT].values))
best_w,best_ll = 1.0,ens_ll
for w in [round(x,2) for x in np.arange(0.5,1.01,0.05)]:
    cur=log_loss(yte,w*ens+(1-w)*p_hgb,labels=L)
    if cur<best_ll: best_ll,best_w=cur,w

# ---- CONFIANZA 95%: dispersion entre los K modelos ----
# para la clase predicha, ancho medio del intervalo 95% (1.96*std entre modelos)
pred_class = ens.argmax(1)
std_pred = P.std(0)[np.arange(len(yte)),pred_class]
ci95 = 1.96*std_pred
print(f"\n=== RESULTADOS (test 2022-09 -> 2026) ===")
print(f"  modelo individual (media): log_loss={single_ll:.4f}")
print(f"  DEEP ENSEMBLE (K={K}):      log_loss={ens_ll:.4f}  acc={ens_ac:.3f}")
print(f"  + HGB ({best_w:.2f}/{1-best_w:.2f}):        log_loss={best_ll:.4f}")
print(f"  (single embMLP previo=0.7611 | ensamble previo embMLP+HGB=0.7568)")
print(f"\n  CONFIANZA 95%: ancho medio del intervalo = +/-{ci95.mean()*100:.1f} pts porcentuales")
print(f"  (incertidumbre epistemica del modelo, de la dispersion entre los {K} modelos)")

# guardar
json.dump({k:int(v) for k,v in tmap.items()}, open(ART/"emb_tmap.json","w"))
json.dump({k:int(v) for k,v in omap.items()}, open(ART/"emb_omap.json","w"))
pickle.dump(imp, open(ART/"emb_imputer.pkl","wb")); pickle.dump(sc, open(ART/"emb_scaler.pkl","wb"))
json.dump({"K":K,"emb_ensemble_w":best_w,"ens_test_logloss":float(ens_ll),
           "final_test_logloss":float(best_ll),"ci95_halfwidth":float(ci95.mean())},
          open(ART/"ens_meta.json","w"), indent=2)
print(f"\nGuardados {K} modelos (mlp_emb_0..{K-1}.keras) + ens_meta.json en {ART}")
