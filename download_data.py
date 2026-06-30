"""
download_data.py
Descarga los datos EXTERNOS necesarios que no se obtienen con los scripts de
scraping propios: las valoraciones historicas de Transfermarkt
(dcaribou/transfermarkt-datasets, bucket publico R2, sin login).

Tras correrlo, ejecuta:  python build_squad_value_history.py
"""
import urllib.request, gzip, shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "transfermarkt_history" / "raw"; OUT.mkdir(parents=True, exist_ok=True)
BASE = "https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data/"
FILES = ["players.csv.gz", "player_valuations.csv.gz"]

for fn in FILES:
    dst = OUT / fn
    print(f"Descargando {fn} ...")
    req = urllib.request.Request(BASE + fn, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=180) as r, open(dst, "wb") as f:
        shutil.copyfileobj(r, f)
    with gzip.open(dst, "rb") as gf, open(OUT / fn[:-3], "wb") as f:   # descomprimir
        shutil.copyfileobj(gf, f)
    print(f"   OK -> {OUT / fn[:-3]}")

print("\nListo. Ahora corre:  python build_squad_value_history.py")
