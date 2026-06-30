"""
collect_transfermarkt.py
Para cada seleccion del Mundial 2026: resuelve su id de Transfermarkt (quick
search), descarga la pagina del plantel y extrae el VALOR DE MERCADO TOTAL
(suma de los valores por jugador), tamano de plantel y edad media.
Cubre el spec §4.3 (value_log) y parte de §2.4.

Uso responsable: UA de navegador, 1 sola pagina por equipo, delay cortes, respeta
bloqueos (si aparece challenge Cloudflare, se registra y se omite; no se evade).

Salida:
    transfermarkt_data/raw/<team_id>.html      pagina cruda
    csv/transfermarkt_squad_values.csv         valores por seleccion
    transfermarkt_data/collect.log
"""
import urllib.request, urllib.parse, re, csv, time, math, unicodedata
from pathlib import Path

def norm(s):
    s = unicodedata.normalize("NFD", str(s))
    s = "".join(c for c in s if unicodedata.category(c) != "Mn").lower()
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()

YOUTH = re.compile(r'(?:^|-)u-?\d|women|frauen|olympic|futsal|amateure|ii$', re.I)

ROOT = Path(r"C:\Scrapping mundial")
RAW  = ROOT / "transfermarkt_data" / "raw"; RAW.mkdir(parents=True, exist_ok=True)
CSV  = ROOT / "csv"
LOG  = ROOT / "transfermarkt_data" / "collect.log"
UA   = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36")
HDRS = {"User-Agent": UA, "Accept-Language": "en-US,en;q=0.9",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8"}
DELAY = 1.6

def log(m):
    print(m)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(m + "\n")

def fetch(url):
    req = urllib.request.Request(url, headers=HDRS)
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read().decode("utf-8", errors="replace")

# overrides: nombre del ANCLA tal como lo muestra Transfermarkt
SEARCH = {"Czechia": "Czech Republic", "Ivory Coast": "Cote d'Ivoire",
          "Turkey": "Türkiye", "Congo-Kinshasa": "DR Congo",
          "Curaçao": "Curacao", "Cape Verde": "Cape Verde",
          "Bosnia and Herzegovina": "Bosnia-Herzegovina"}

def resolve_id(name):
    q = SEARCH.get(name, name)
    url = "https://www.transfermarkt.com/schnellsuche/ergebnis/schnellsuche?query=" + urllib.parse.quote(q)
    html = fetch(url)
    pairs = re.findall(r'href="/([a-z0-9\-]+)/startseite/verein/(\d+)"[^>]*>([^<]+)</a>', html)
    targets = {norm(q), norm(name)}
    # la seleccion nacional es el verein cuyo texto-ancla == nombre del pais (no juvenil/club)
    for slug, vid, txt in pairs:
        if YOUTH.search(slug):
            continue
        if norm(txt) in targets:
            return vid, slug
    return None, None

def parse_value(num, suf):
    v = float(num.replace(",", ""))
    suf = (suf or "").lower()
    if suf == "bn": return v * 1000.0          # en millones €
    if suf == "m":  return v
    if suf in ("k", "th."): return v / 1000.0
    return v / 1_000_000.0                       # sin sufijo = € absolutos

def parse_team(html):
    vals = re.findall(r'/marktwertverlauf/spieler/\d+">\s*€([\d.,]+)(bn|m|k|Th\.)?', html, re.I)
    total_m = sum(parse_value(n, s) for n, s in vals)
    age = re.search(r'(?:Average age|Altersdurchschnitt)[^0-9]*([0-9]+[.,]?[0-9]*)', html, re.I)
    squad = re.search(r'(?:Squad size|Kadergröße)[^0-9]*([0-9]+)', html, re.I)
    return {
        "squad_size": int(squad.group(1)) if squad else len(vals),
        "avg_age": (age.group(1).replace(",", ".") if age else ""),
        "total_market_value_eur_m": round(total_m, 2),
        "n_player_values": len(vals),
    }

teams = list(csv.DictReader(open(CSV / "wc2026_teams.csv", encoding="utf-8")))
rows = []
ok = blocked = fail = 0
log(f"=== Transfermarkt: {len(teams)} selecciones WC2026 ===")
for i, tm in enumerate(teams, 1):
    name, tid = tm["team_name"], tm["team_id"]
    try:
        vid, slug = resolve_id(name)
        time.sleep(DELAY)
        if not vid:
            fail += 1; log(f"[{i}/48] {name}: sin id"); continue
        html = fetch(f"https://www.transfermarkt.com/{slug}/startseite/verein/{vid}")
        (RAW / f"{tid}.html").write_text(html, encoding="utf-8")
        if re.search(r"Just a moment|cf-mitigated|Attention Required", html):
            blocked += 1; log(f"[{i}/48] {name}: challenge Cloudflare -> omitido"); time.sleep(DELAY); continue
        d = parse_team(html)
        mv_eur = d["total_market_value_eur_m"] * 1_000_000
        d.update({"team_id": tid, "team_name": name, "tm_verein_id": vid, "tm_slug": slug,
                  "value_log": round(math.log(mv_eur), 4) if mv_eur > 0 else ""})
        rows.append(d); ok += 1
        log(f"[{i}/48] {name} (id={vid}): €{d['total_market_value_eur_m']:.1f}m, "
            f"plantel {d['squad_size']}, edad {d['avg_age']}")
    except Exception as e:
        fail += 1; log(f"[{i}/48] {name}: ERROR {e}")
    time.sleep(DELAY)

cols = ["team_id","team_name","tm_verein_id","tm_slug","squad_size","avg_age",
        "total_market_value_eur_m","value_log","n_player_values"]
with open(CSV / "transfermarkt_squad_values.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
    for r in rows: w.writerow({k: r.get(k, "") for k in cols})
log(f"=== Fin. OK={ok} bloqueados={blocked} fallos={fail} -> csv/transfermarkt_squad_values.csv")
