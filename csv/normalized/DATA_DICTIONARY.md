# Diccionario de datos — datasets normalizados

Esquema canonico comun. **Clave de unión entre datasets: `team_id` (ISO3).**

## team_index.csv
| columna | tipo | descripción |
|---|---|---|
| team_id | str(ISO3) | clave canónica de selección (FIFA countryCode; para defunctas, código Elo en mayúsculas) |
| team_name | str | nombre en inglés |
| elo_code | str(2) | código original de eloratings.net |
| confederation | str | UEFA/CONMEBOL/… (vacío si solo-Elo) |
| id_source | str | `fifa` (ISO3 real) o `elo_only` (defuncta/minoritaria) |

## matches.csv  (historial de partidos + Elo, **una fila por partido**)
| columna | tipo | descripción |
|---|---|---|
| match_id | str | `YYYYMMDD_HOME_AWAY` |
| date | date | ISO YYYY-MM-DD |
| date_imputed | 0/1 | 1 si día/mes era desconocido ('00') e imputado a 01 |
| home_team_id, away_team_id | str(ISO3) | une con team_index |
| home_score, away_score | int | marcador final (90') |
| label | 0/1/2 | 0=local, 1=empate, 2=visitante (target) |
| tournament_code | str | código original eloratings (F, WC, …) |
| tournament_type | cat | friendly/world_cup/continental/nations_league/… |
| host_team_id | str | sede (ISO3) o vacío |
| is_neutral | 0/1 | sede neutral |
| home_advantage | 0/1 | local juega en su país |
| home_elo, away_elo | float | Elo asociado al partido (⚠ usar shift(1) para evitar leakage) |
| home_rank, away_rank | int | ranking mundial Elo |

## fifa_rankings.csv  (ranking FIFA histórico, **una fila por equipo y fecha**)
| columna | tipo | descripción |
|---|---|---|
| date | date | fecha de publicación |
| team_id | str(ISO3) | une con team_index/matches |
| team_name | str | nombre |
| confederation | str | confederación |
| fifa_rank, fifa_previous_rank | int | posición actual/previa |
| fifa_points, fifa_previous_points | float | puntos actual/previo |
| era_post_2018 | 0/1 | 1 desde 2018-08 (algoritmo SUM; normalizar escala por bloque) |

## Notas de integración
- Une cualquier par por `team_id`. Para features pre-partido del ranking FIFA,
  haz *as-of join*: por cada partido toma la última fila FIFA con `date` < fecha del partido.
- Normaliza `fifa_points` por separado en cada `era_post_2018` (ruptura de escala 2018).
- Para Elo, usa el valor **previo** de cada selección (shift temporal) — nunca el del propio partido.
