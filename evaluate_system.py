"""
evaluate_system.py
=========================================================================
Evidencia cuantitativa para JUSTIFICAR cada decision de diseno:
  (1) Comparacion de modelos        -> capacidad predictiva (log-loss/Brier/acc/ECE)
  (2) Metodos de calibracion        -> calibracion probabilistica (ECE, log-loss)
  (3) Ensamble MLP+GBM              -> capacidad predictiva
  (4) Ablacion de grupos de features -> justifica cada feature
  (5) TimeSeriesSplit CV            -> robustez frente a datos futuros
Todo con split TEMPORAL (sin leakage). Imprime tablas listas para el informe.
=========================================================================
"""
from __future__ import annotations
import os, json, pickle, warnings
import tfquiet  # noqa: silencia logs de TensorFlow (antes de keras)
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import log_loss, accuracy_score, brier_score_loss
import keras

ROOT = Path(r"C:\Scrapping mundial"); ML = ROOT / "csv/ml"; ART = ML / "artifacts"
SEED = 42; VAL_START, TEST_START = "2021-06-01", "2022-09-01"
ID_TARGET = {"match_id","date","home_team_id","away_team_id","label",
             "home_score","away_score","goal_diff","total_goals","tournament_type"}

df = pd.read_csv(ML/"training_dataset.csv", parse_dates=["date"])
FEAT = [c for c in df.columns if c not in ID_TARGET]
tr = df[df.date < VAL_START]; va = df[(df.date>=VAL_START)&(df.date<TEST_START)]; te = df[df.date>=TEST_START]
imp = SimpleImputer(strategy="median").fit(tr[FEAT].values)
sc = StandardScaler().fit(imp.transform(tr[FEAT].values))
Xtr_r, Xva_r, Xte_r = imp.transform(tr[FEAT].values), imp.transform(va[FEAT].values), imp.transform(te[FEAT].values)
Xtr, Xva, Xte = sc.transform(Xtr_r), sc.transform(Xva_r), sc.transform(Xte_r)
ytr, yva, yte = tr.label.values, va.label.values, te.label.values
L = [0,1,2]

def ece(y, p, bins=10):
    conf = p.max(1); pred = p.argmax(1); acc = (pred==y).astype(float)
    e = 0.0
    for b in np.linspace(0,1,bins+1)[1:]:
        m = (conf> b-1/bins)&(conf<=b)
        if m.sum(): e += m.mean()*abs(acc[m].mean()-conf[m].mean())
    return e
def mbrier(y,p): oh=np.zeros_like(p); oh[np.arange(len(y)),y]=1; return np.mean(np.sum((p-oh)**2,1))
def row(n,y,p): return dict(modelo=n, log_loss=log_loss(y,p,labels=L), brier=mbrier(y,p),
                            acc=accuracy_score(y,p.argmax(1)), ECE=ece(y,p))

# ---------- (1) modelos ----------
hgb = pickle.load(open(ART/"hgb.pkl","rb")); mlp = keras.models.load_model(ART/"mlp.keras")
p_prior = np.tile(np.bincount(ytr,minlength=3)/len(ytr),(len(yte),1))
lr = LogisticRegression(max_iter=1000).fit(Xtr[:,[FEAT.index("elo_diff")]],ytr)
p_lr = lr.predict_proba(Xte[:,[FEAT.index("elo_diff")]])
p_hgb = hgb.predict_proba(Xte_r); p_mlp = mlp.predict(Xte,verbose=0)
T1 = pd.DataFrame([row("baseline_prior",yte,p_prior), row("logreg_elo_diff",yte,p_lr),
                   row("HistGradBoosting",yte,p_hgb), row("MLP_keras",yte,p_mlp)])
print("\n(1) CAPACIDAD PREDICTIVA (test 2022-09 -> 2026)\n"+T1.to_string(index=False,float_format=lambda x:f"{x:.4f}"))

# ---------- (2) calibracion (temperature scaling vs isotonic vs none) sobre MLP ----------
def temp_scale(logits, y):
    f = lambda T: log_loss(y, _sm(logits/ T), labels=L)
    return minimize_scalar(f, bounds=(0.5,5), method="bounded").x
def _sm(z): z=z-z.max(1,keepdims=True); e=np.exp(z); return e/e.sum(1,keepdims=True)
log_va = np.log(np.clip(mlp.predict(Xva,verbose=0),1e-9,1)); log_te = np.log(np.clip(p_mlp,1e-9,1))
T = temp_scale(log_va, yva)
p_temp = _sm(log_te/T)
from sklearn.isotonic import IsotonicRegression
pv = mlp.predict(Xva,verbose=0)
iso=[IsotonicRegression(out_of_bounds="clip").fit(pv[:,k],(yva==k)) for k in range(3)]
p_iso = np.column_stack([iso[k].transform(p_mlp[:,k]) for k in range(3)]); p_iso/=p_iso.sum(1,keepdims=True)
T2 = pd.DataFrame([row("MLP sin calibrar",yte,p_mlp), row(f"MLP temperature(T={T:.2f})",yte,p_temp),
                   row("MLP isotonic/clase",yte,p_iso)])
print("\n(2) CALIBRACION PROBABILISTICA (MLP)\n"+T2.to_string(index=False,float_format=lambda x:f"{x:.4f}"))

# ---------- (3) ensamble ----------
for w in [0.3,0.5,0.7]:
    pe = w*p_mlp+(1-w)*p_hgb
    print(f"(3) ensamble {w:.1f}*MLP+{1-w:.1f}*HGB  log_loss={log_loss(yte,pe,labels=L):.4f} acc={accuracy_score(yte,pe.argmax(1)):.3f}") if w==0.5 else None
T3=pd.DataFrame([row(f"ensamble {w:.1f}MLP+{1-w:.1f}HGB",yte,w*p_mlp+(1-w)*p_hgb) for w in [0.3,0.4,0.5,0.6,0.7]])
print("\n(3) ENSAMBLE\n"+T3.to_string(index=False,float_format=lambda x:f"{x:.4f}"))

# ---------- (4) ablacion de grupos de features (CV temporal) ----------
groups = {
 "Elo":[c for c in FEAT if c.startswith("elo")],
 "+Forma/EMA":[c for c in FEAT if "form" in c or "ema" in c],
 "+FIFA":[c for c in FEAT if "fifa" in c],
 "+Contexto/Descanso/H2H":[c for c in FEAT if c in("is_neutral","home_advantage","tourn_importance") or "rest" in c or "matches_30d" in c or "h2h" in c],
 "+ValorMercado(TM)":[c for c in FEAT if c.startswith(("home_sv","away_sv","sv_"))],
}
Xall=imp.transform(df[FEAT].values); yall=df.label.values; tss=TimeSeriesSplit(5)
cols=[]; print("\n(4) ABLACION DE FEATURES (TimeSeriesSplit CV log-loss, menor=mejor)")
for name,gc in groups.items():
    cols += gc; idx=[FEAT.index(c) for c in cols]
    cv=[log_loss(yall[tei],HistGradientBoostingClassifier(learning_rate=0.05,max_iter=300,random_state=SEED)
        .fit(Xall[tri][:,idx],yall[tri]).predict_proba(Xall[tei][:,idx]),labels=L) for tri,tei in tss.split(Xall)]
    print(f"   {name:26} ({len(cols):2d} feats)  CV={np.mean(cv):.4f} +/- {np.std(cv):.4f}")

# ---------- (5) robustez ----------
cv=[log_loss(yall[tei],HistGradientBoostingClassifier(learning_rate=0.05,max_iter=400,l2_regularization=1.0,random_state=SEED)
    .fit(Xall[tri],yall[tri]).predict_proba(Xall[tei]),labels=L) for tri,tei in tss.split(Xall)]
print(f"\n(5) ROBUSTEZ (HGB, full): CV log-loss por fold = {[round(c,3) for c in cv]}")
print(f"    media={np.mean(cv):.4f}  std={np.std(cv):.4f}  (std bajo => estable frente a datos futuros)")
