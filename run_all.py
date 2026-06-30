"""
run_all.py
=========================================================================
Ejecuta TODO el pipeline de prediccion del Mundial 2026 en orden, de forma
reproducible. Cada paso corre con el Python del venv (.venv) y se detiene si
alguno falla.

Pasos:
  1. collect_fifa_wc2026.py     actualiza resultados del Mundial (API oficial FIFA)
  2. build_squad_value_history  valor de mercado historico por seleccion (si hay raw TM)
  3. build_training_dataset.py  dataset de entrenamiento anti-leakage (+ integra Mundial)
  4. train_models.py            baseline/HGB/MLP + Poisson + artefactos
  5. mlp_embeddings.py          MLP con entity embeddings (modelo de produccion)
  6. simulate_tournament.py     Monte Carlo del bracket (prob de campeon)
  7. bracket_schema.py          esquema de posiciones estilo FIFA

Uso:
  python run_all.py                 # pipeline completo
  python run_all.py --skip-train    # solo refresca datos + simula + esquema (rapido)
=========================================================================
"""
import sys, subprocess, time, argparse
from pathlib import Path

ROOT = Path(r"C:\Scrapping mundial")
PY = sys.executable   # usar el mismo interprete (idealmente .venv\Scripts\python.exe)

# (label, script, is_train, critical)  critical=False -> si falla, advierte y continua
STEPS = [
    ("Actualizar resultados FIFA",      "collect_fifa_wc2026.py",   False, False),
    ("Valor de mercado historico",      "build_squad_value_history.py", True, False),
    ("Construir dataset entrenamiento", "build_training_dataset.py", True,  True),
    ("Entrenar modelos base + Poisson", "train_models.py",          True,  True),
    ("Deep ensemble embMLP (produccion)", "train_ensemble.py",      True,  True),
    ("Simulacion Monte Carlo torneo",   "simulate_tournament.py",   False, True),
    ("Esquema de posiciones (FIFA)",    "bracket_schema.py",        False, True),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-train", action="store_true",
                    help="salta los pasos de entrenamiento (marcados is_train)")
    args = ap.parse_args()

    print(f"Interprete: {PY}")
    if ".venv" not in PY:
        print("AVISO: no parece el venv. Ejecuta con .venv\\Scripts\\python.exe run_all.py")

    t0 = time.time(); ok = 0
    for i, (label, script, is_train, critical) in enumerate(STEPS, 1):
        if args.skip_train and is_train:
            print(f"\n[{i}/{len(STEPS)}] (SALTADO) {label}")
            continue
        if not (ROOT / script).exists():
            print(f"\n[{i}/{len(STEPS)}] (NO EXISTE {script}) {label} -- omitido")
            continue
        print(f"\n{'='*64}\n[{i}/{len(STEPS)}] {label}  ->  {script}\n{'='*64}")
        ts = time.time()
        r = subprocess.run([PY, str(ROOT / script)], cwd=str(ROOT))
        dt = time.time() - ts
        if r.returncode != 0:
            if critical:
                print(f"\n[FALLO CRITICO] {script} (exit {r.returncode}) tras {dt:.0f}s. Pipeline detenido.")
                sys.exit(r.returncode)
            print(f"[AVISO] {script} fallo (exit {r.returncode}, p.ej. red); se continua con datos locales.")
            continue
        print(f"[OK] {script}  ({dt:.0f}s)")
        ok += 1

    print(f"\n{'='*64}\nPIPELINE COMPLETO: {ok} pasos OK en {time.time()-t0:.0f}s")
    print("Salidas clave: csv/ml/training_dataset.csv, csv/ml/artifacts/,")
    print("               csv/ml/tournament_simulation.csv, ESQUEMA_MUNDIAL.md")


if __name__ == "__main__":
    main()
