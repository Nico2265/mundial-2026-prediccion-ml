# Datos de scraping — Proyecto Predicción Mundial

Carpeta de datos recolectados para el modelo de predicción de fútbol internacional.

## Qué hay aquí

```
C:\Scrapping mundial\
├── www.eloratings.net\        # MIRROR generado por Scrape-AnySite.ps1 (-RenderJS)
│   ├── site\                  #   HTML renderizado (DOM con la tabla de ranking) + assets JS/CSS
│   ├── texto\                 #   texto plano extraído (UTF-8)
│   └── manifest.csv           #   registro por URL (estado, tipo, bytes, hash)
├── eloratings_data\
│   ├── raw_tsv\               # ficheros .tsv crudos de eloratings.net (la "fuente" real)
│   └── collect_*.log          # log de la recolección estructurada
├── csv\                       # >>> DATOS LIMPIOS LISTOS PARA ML <<<
│   ├── elo_team_index.csv     #   code -> nombre de selección
│   ├── elo_yearly_rankings.csv#   ranking Elo por año (2018-2026): año, rank, code, nombre, elo
│   └── matches_elo.csv        #   histórico partido-a-partido con Elo y rank de ambos equipos
├── collect_eloratings.ps1     # script recolector + normalizador a CSV
└── README.md
```

## Resultado por fuente del `football_ml_dataset_specification.md`

El script `Scrape-AnySite.ps1` **respeta robots.txt y los bloqueos (403/429/503) y no
evade Cloudflare ni CAPTCHAs** (por diseño). Resultado real de cada fuente:

| Fuente (spec) | Estado | Qué se obtuvo |
|---|---|---|
| **eloratings.net** | ✅ Recolectado | Mirror + **datos estructurados TSV** → `matches_elo.csv`, rankings. Cubre a la vez **historial de partidos** y **dataset Elo** (1872→2026). |
| **FIFA ranking** | ⚠️ Parcial | Responde (HTML Next.js), pero el ranking vive en JSON/JS embebido; requiere parser específico. Recomendado: dumps de Kaggle. |
| **FBref (xG/xGA)** | ❌ 403 | Anti-bot. El script respeta el bloqueo. Límite 20 req/min del propio sitio. |
| **Transfermarkt (valores/bajas)** | ❌ 502/Cloudflare | El spec ya lo marca "Cloudflare agresivo". Requiere Playwright + antihuellas (fuera del alcance de este mirror). |
| **SofaScore** | ❌ 403 | API privada con firma. Requiere clonar cabeceras/tokens. |
| **Historial Kaggle / FIFA dumps** | ➡️ Vía recomendada | Para estas fuentes el propio spec indica **descarga directa de CSV**, no scraping. |

> **Nota importante:** eloratings.net cubre lo más valioso (Elo + resultados) en un solo
> sitio scrapeable. Para xG/xGA (FBref), valores de mercado (Transfermarkt) y ratings
> en vivo (SofaScore) la vía legítima NO es un mirror genérico, sino clientes
> específicos que respeten sus límites/ToS, o datasets compilados en Kaggle.

## `matches_elo.csv` — columnas

| Columna | Descripción |
|---|---|
| `date` | Fecha del partido (YYYY-MM-DD) |
| `home_team`, `away_team` | Códigos de selección (ver `elo_team_index.csv`) |
| `home_score`, `away_score` | Marcador final |
| `tournament_code`, `tournament` | Tipo de torneo (F, WC, WCQ, EC, NL, CA…) |
| `host` | Código del país sede |
| `is_neutral` | 1 si la sede no es ni local ni visitante |
| `home_advantage` | 1 si el local juega en su país |
| `home_elo`, `away_elo` | Elo de ambos (registrado por eloratings para ese partido) |
| `home_rank`, `away_rank` | Ranking mundial Elo de ambos |

### ⚠️ Nota de *data leakage* (leer antes de entrenar)
Los `home_elo`/`away_elo` de eloratings corresponden al rating **asociado al partido**.
Para entrenar sin fuga temporal, usa el Elo **previo** de cada selección: ordena por
fecha y por equipo, y aplica `shift(1)` para tomar el último Elo conocido **antes** de
la fecha del partido. Lo mismo aplica a cualquier ventana móvil (forma, H2H).

## Datasets adicionales (prioridad: selecciones del Mundial 2026)

`csv/wc2026_teams.csv` lista las **48 selecciones** del Mundial 2026 (team_id ISO3,
elo_code, confederación), usada para priorizar la recolección.

| Fuente | Estado | Salida | Cubre del spec |
|---|---|---|---|
| **StatsBomb Open Data** (GitHub, gratis) | ✅ | `csv/statsbomb_wc_matches_xg.csv` (128 partidos), `csv/statsbomb_team_xg_summary.csv` (xG/xGA por equipo) | §4.1 xG/xGA (sustituto abierto de FBref). Mundiales 2018+2022 |
| **OpenFootball** (GitHub, gratis) | ✅ | `csv/openfootball_wc_matches.csv` (232 partidos 2018/2022/**2026**) | §2.2 estructura/resultados/goleadores de Mundiales |
| **Transfermarkt** | ✅ (best-effort) | `csv/transfermarkt_squad_values.csv` | §4.3 valor de mercado total, plantel, edad (`value_log`) |
| EA Sports FC (Kaggle) | ⏳ requiere login Kaggle | — | §4.2 atributos de jugador |
| FBref / SofaScore | ❌ bloqueados | — | (usar StatsBomb en su lugar) |

Scripts: `collect_statsbomb.py`, `collect_openfootball.py`, `collect_transfermarkt.py`.

## Reproducir
```powershell
# Mirror (uso del método solicitado):
& "C:\Users\nicof\Downloads\Scrape-AnySite.ps1" "https://www.eloratings.net/" `
    -OutputRoot "C:\Scrapping mundial" -RenderJS -MaxPages 5

# Recolección estructurada + CSV:
& "C:\Scrapping mundial\collect_eloratings.ps1"
```
