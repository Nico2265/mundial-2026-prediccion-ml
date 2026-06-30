<#
  collect_eloratings.ps1
  Recolecta los datos ESTRUCTURADOS de eloratings.net (ficheros .tsv que la SPA
  carga por JavaScript y que el mirror HTML generico no captura) y los normaliza
  a CSV limpios y listos para el pipeline de ML.

  Salida bajo: C:\Scrapping mundial\eloratings_data\
      raw_tsv\        ficheros .tsv crudos descargados (UTF-8)
      ..\csv\         CSV finales (teams index, yearly rankings, matches+elo)
      collect.log     log de ejecucion

  Uso responsable: delay entre peticiones, respeta bloqueos, no evade nada.
#>
[CmdletBinding()]
param(
  [string] $Root      = "C:\Scrapping mundial",
  [int]    $DelayMs   = 600,
  [int[]]  $YearRange = @(2018,2019,2020,2021,2022,2023,2024,2025,2026)
)

$ErrorActionPreference = "Stop"
$ProgressPreference    = "SilentlyContinue"
try { [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12 } catch {}

$ua      = "Mozilla/5.0 (compatible; SiteMirror/3.0; archivado/migracion de contenido)"
$base    = "https://www.eloratings.net"
$dataDir = Join-Path $Root "eloratings_data"
$rawDir  = Join-Path $dataDir "raw_tsv"
$csvDir  = Join-Path $Root "csv"
$log     = Join-Path $dataDir ("collect_{0}.log" -f (Get-Date -Format "yyyyMMdd_HHmmss"))
foreach ($d in @($dataDir,$rawDir,$csvDir)) { if (-not (Test-Path $d)) { New-Item -ItemType Directory -Path $d -Force | Out-Null } }

function Log([string]$m){ $l = "[{0}] {1}" -f (Get-Date -Format HH:mm:ss), $m; Write-Host $l; try { Add-Content -Path $log -Value $l -Encoding UTF8 -ErrorAction Stop } catch {} }

# Descarga un .tsv como texto UTF-8; lo guarda crudo en raw_tsv. Devuelve $null si falla.
function Get-Tsv([string]$name){
  $url = "$base/$name"
  try {
    $r = Invoke-WebRequest -Uri $url -UserAgent $ua -TimeoutSec 40 -UseBasicParsing
    $txt = [System.Text.Encoding]::UTF8.GetString($r.RawContentStream.ToArray())
    [System.IO.File]::WriteAllText((Join-Path $rawDir $name), $txt, (New-Object System.Text.UTF8Encoding($false)))
    return $txt
  } catch {
    $code=0; try{ if($_.Exception.Response){$code=[int]$_.Exception.Response.StatusCode} }catch{}
    Log ("  ! fallo {0} (code={1})" -f $name,$code); return $null
  }
}

function Clean([string]$s){ if($null -eq $s){return ""}; ($s -replace "`r","").Trim() }
function CsvQ([string]$s){ '"' + ((Clean $s) -replace '"','""') + '"' }
# eloratings nombra los ficheros por equipo: espacios->guion_bajo, acentos->ASCII
function To-FileName([string]$name){
  $n = $name.Normalize([Text.NormalizationForm]::FormD)
  $sb = New-Object System.Text.StringBuilder
  foreach($ch in $n.ToCharArray()){
    if([Globalization.CharUnicodeInfo]::GetUnicodeCategory($ch) -ne [Globalization.UnicodeCategory]::NonSpacingMark){ [void]$sb.Append($ch) }
  }
  ($sb.ToString().Normalize([Text.NormalizationForm]::FormC) -replace " ","_")
}

Log "=== Inicio recoleccion eloratings.net ==="

# ---------------------------------------------------------------------------
# 1) Indice de equipos: code -> name  (en.teams.tsv)
# ---------------------------------------------------------------------------
$teamsTxt = Get-Tsv "en.teams.tsv"
$code2name = @{}
$teamRows  = New-Object System.Collections.Generic.List[string]
$teamRows.Add("team_code,team_name")
if ($teamsTxt) {
  foreach ($ln in ($teamsTxt -split "`n")) {
    if ([string]::IsNullOrWhiteSpace($ln)) { continue }
    $c = $ln -split "`t"
    if ($c.Count -ge 2) {
      $code = Clean $c[0]; $name = Clean $c[1]
      if ($code -like "*_loc") { continue }   # filas auxiliares de gramática locativa, no equipos
      if ($code -and $name) { $code2name[$code] = $name; $teamRows.Add((CsvQ $code)+","+(CsvQ $name)) }
    }
  }
}
[System.IO.File]::WriteAllLines((Join-Path $csvDir "elo_team_index.csv"), $teamRows, (New-Object System.Text.UTF8Encoding($false)))
Log ("Equipos en indice: {0}" -f $code2name.Count)
Start-Sleep -Milliseconds $DelayMs

# ---------------------------------------------------------------------------
# 2) Rankings anuales (snapshot de fuerza por anio)  -> elo_yearly_rankings.csv
#    Formato anual: col0 flecha, col1 rank, col2 code, col3 elo_rating, ...
# ---------------------------------------------------------------------------
$yrRows = New-Object System.Collections.Generic.List[string]
$yrRows.Add("year,rank,team_code,team_name,elo_rating")
foreach ($y in $YearRange) {
  $t = Get-Tsv "$y.tsv"
  if ($t) {
    $n=0
    foreach ($ln in ($t -split "`n")) {
      if ([string]::IsNullOrWhiteSpace($ln)) { continue }
      $c = $ln -split "`t"
      if ($c.Count -ge 4) {
        $rank=Clean $c[1]; $code=Clean $c[2]; $elo=Clean $c[3]
        $nm = if($code2name.ContainsKey($code)){$code2name[$code]}else{$code}
        $yrRows.Add(("{0},{1},{2},{3},{4}" -f $y,$rank,(CsvQ $code),(CsvQ $nm),$elo)); $n++
      }
    }
    Log ("Anio {0}: {1} equipos" -f $y,$n)
  }
  Start-Sleep -Milliseconds $DelayMs
}
[System.IO.File]::WriteAllLines((Join-Path $csvDir "elo_yearly_rankings.csv"), $yrRows, (New-Object System.Text.UTF8Encoding($false)))

# ---------------------------------------------------------------------------
# 3) Historial partido-a-partido por equipo (matches + Elo + rank por partido)
#    Fichero por equipo: <Nombre>.tsv  (16 columnas). Se deduplican partidos.
#    Cols: 0 year 1 mon 2 day 3 home 4 away 5 hs 6 as 7 tourn 8 host
#          9 (peso) 10 home_elo 11 away_elo 12 h_rankchg 13 a_rankchg 14 h_rank 15 a_rank
# ---------------------------------------------------------------------------
$tourMap = @{ "F"="Friendly"; "WC"="World Cup"; "WCQ"="WC Qualifier"; "OG"="Olympics";
  "EC"="Euro"; "ECQ"="Euro Qualifier"; "CA"="Copa America"; "AC"="Asian Cup";
  "AF"="Africa Cup"; "CC"="Confederations Cup"; "NL"="Nations League"; "GC"="Gold Cup";
  "CO"="Continental"; "CQ"="Continental Qualifier" }

$seen = New-Object System.Collections.Generic.HashSet[string]
$mRows = New-Object System.Collections.Generic.List[string]
$mRows.Add("date,home_team,away_team,home_score,away_score,tournament_code,tournament,host,is_neutral,home_advantage,home_elo,away_elo,home_rank,away_rank")

$names = @($code2name.Values | Sort-Object -Unique)
if ($names.Count -eq 0) { Log "Sin indice de equipos; se omite historial por equipo." }
$idx=0
foreach ($name in $names) {
  $idx++
  $file = (To-FileName $name) + ".tsv"
  $t = Get-Tsv $file
  if ($t) {
    $mc=0
    foreach ($ln in ($t -split "`n")) {
      if ([string]::IsNullOrWhiteSpace($ln)) { continue }
      $c = $ln -split "`t"
      if ($c.Count -lt 12) { continue }
      $yy=Clean $c[0]; $mm=Clean $c[1]; $dd=Clean $c[2]
      if ($yy -notmatch '^\d{4}$') { continue }
      $date = "{0}-{1}-{2}" -f $yy,$mm.PadLeft(2,'0'),$dd.PadLeft(2,'0')
      $homeT=Clean $c[3]; $awayT=Clean $c[4]
      $key = "$date|$homeT|$awayT"
      if ($seen.Contains($key)) { continue }
      [void]$seen.Add($key)
      $hs=Clean $c[5]; $as=Clean $c[6]; $tc=Clean $c[7]; $hostT=Clean $c[8]
      $helo=Clean $c[10]; $aelo=Clean $c[11]
      $hrank = if($c.Count -ge 15){Clean $c[14]}else{""}
      $arank = if($c.Count -ge 16){Clean $c[15]}else{""}
      $tname = if($tourMap.ContainsKey($tc)){$tourMap[$tc]}else{$tc}
      $neutral = if($hostT -ne "" -and $hostT -ne $homeT -and $hostT -ne $awayT){1}else{0}
      $homeAdv = if($hostT -eq $homeT){1}else{0}
      $mRows.Add(("{0},{1},{2},{3},{4},{5},{6},{7},{8},{9},{10},{11},{12},{13}" -f `
        $date,(CsvQ $homeT),(CsvQ $awayT),$hs,$as,(CsvQ $tc),(CsvQ $tname),(CsvQ $hostT),`
        $neutral,$homeAdv,$helo,$aelo,$hrank,$arank))
      $mc++
    }
    if ($idx % 20 -eq 0) { Log ("  [{0}/{1}] {2}: +{3} partidos (total unicos {4})" -f $idx,$names.Count,$name,$mc,$seen.Count) }
  }
  Start-Sleep -Milliseconds $DelayMs
}
[System.IO.File]::WriteAllLines((Join-Path $csvDir "matches_elo.csv"), $mRows, (New-Object System.Text.UTF8Encoding($false)))
Log ("Partidos unicos totales: {0}" -f $seen.Count)
Log "=== Fin recoleccion ==="
"OK teams=$($code2name.Count) matches=$($seen.Count)"
