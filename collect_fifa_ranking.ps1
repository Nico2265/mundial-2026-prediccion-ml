<#
  collect_fifa_ranking.ps1
  Extrae el historial del Ranking Mundial FIFA (masculino) desde la API JSON
  publica que usa la web de FIFA:
      https://inside.fifa.com/api/ranking-overview?locale=en&dateId=<ID>

  Los <ID> se obtienen del JSON embebido (__NEXT_DATA__) de la pagina del ranking.
  Funcionan los IDs historicos con formato 'idXXXXX' (1992-12 -> 2025-09, 211 equipos
  por edicion). Las 6 ediciones mas recientes (formato 'FRS_*') aun no estan expuestas
  por este endpoint y se omiten (se registran en el log).

  Salida:
      C:\Scrapping mundial\fifa_data\raw_json\   respuestas JSON crudas por fecha
      C:\Scrapping mundial\csv\fifa_rankings.csv  CSV normalizado
#>
[CmdletBinding()]
param(
  [string] $Root    = "C:\Scrapping mundial",
  [int]    $DelayMs = 350
)
$ErrorActionPreference = "Stop"
$ProgressPreference    = "SilentlyContinue"
# Cultura invariante -> decimales con punto en el CSV (no coma)
[System.Threading.Thread]::CurrentThread.CurrentCulture = [System.Globalization.CultureInfo]::InvariantCulture
try { [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12 } catch {}

$ua  = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
$hdr = @{ "Accept"="application/json"; "Referer"="https://www.fifa.com/fifa-world-ranking/men" }

$dataDir = Join-Path $Root "fifa_data"
$rawDir  = Join-Path $dataDir "raw_json"
$csvDir  = Join-Path $Root "csv"
$log     = Join-Path $dataDir ("collect_fifa_{0}.log" -f (Get-Date -Format "yyyyMMdd_HHmmss"))
foreach($d in @($dataDir,$rawDir,$csvDir)){ if(-not(Test-Path $d)){ New-Item -ItemType Directory -Path $d -Force | Out-Null } }
function Log([string]$m){ $l="[{0}] {1}" -f (Get-Date -Format HH:mm:ss),$m; Write-Host $l; try{ Add-Content -Path $log -Value $l -Encoding UTF8 -ErrorAction Stop }catch{} }
function CsvQ([string]$s){ if($null -eq $s){return '""'}; '"' + ($s -replace '"','""') + '"' }

Log "=== Inicio recoleccion Ranking FIFA ==="

# 1) Obtener la lista de ediciones (dateIds) del JSON embebido
$page = Invoke-WebRequest -Uri "https://www.fifa.com/fifa-world-ranking/men" -UserAgent $ua -TimeoutSec 40 -UseBasicParsing
$html = [System.Text.Encoding]::UTF8.GetString($page.RawContentStream.ToArray())
$nd   = [regex]::Match($html,'(?s)<script id="__NEXT_DATA__" type="application/json">(.*?)</script>').Groups[1].Value
$dates = ($nd | ConvertFrom-Json).props.pageProps.pageData.ranking.allAvailableDates
$work = @($dates | Where-Object { $_.id -like 'id*' })
Log ("Ediciones totales={0}  utilizables(idXXXXX)={1}  omitidas(FRS_*)={2}" -f $dates.Count,$work.Count,($dates.Count-$work.Count))

# 2) Recorrer cada edicion y volcar filas
$rows = New-Object System.Collections.Generic.List[string]
$rows.Add("date,date_id,rank,previous_rank,team_id,team_name,total_points,previous_points,confederation,id_team")
$ok=0; $empty=0; $err=0; $i=0
foreach($d in $work){
  $i++
  $did = $d.id; $dt = $d.date
  $u = "https://inside.fifa.com/api/ranking-overview?locale=en&dateId=$did"
  try {
    $resp = Invoke-WebRequest -Uri $u -Headers $hdr -UserAgent $ua -TimeoutSec 30 -UseBasicParsing
    $txt = [System.Text.Encoding]::UTF8.GetString($resp.RawContentStream.ToArray())
    [System.IO.File]::WriteAllText((Join-Path $rawDir "$did.json"), $txt, (New-Object System.Text.UTF8Encoding($false)))
    $o = $txt | ConvertFrom-Json
    $rk = @($o.rankings)
    if($rk.Count -eq 0){ $empty++; if($i % 30 -eq 0){ Log ("  [{0}/{1}] {2} vacio" -f $i,$work.Count,$dt) }; Start-Sleep -Milliseconds $DelayMs; continue }
    foreach($it in $rk){
      $ri = $it.rankingItem
      $conf = if($it.tag){ $it.tag.text } else { "" }
      $tp = if($null -ne $ri.totalPoints){ [string]::Format([System.Globalization.CultureInfo]::InvariantCulture,"{0}",$ri.totalPoints) } else { "" }
      $pp = if($null -ne $it.previousPoints){ [string]::Format([System.Globalization.CultureInfo]::InvariantCulture,"{0}",$it.previousPoints) } else { "" }
      $rows.Add(("{0},{1},{2},{3},{4},{5},{6},{7},{8},{9}" -f `
        $dt,$did,$ri.rank,$ri.previousRank,(CsvQ $ri.countryCode),(CsvQ $ri.name),$tp,$pp,(CsvQ $conf),(CsvQ ([string]$ri.idTeam))))
    }
    $ok++
    if($i % 30 -eq 0){ Log ("  [{0}/{1}] {2}: {3} equipos (filas {4})" -f $i,$work.Count,$dt,$rk.Count,$rows.Count) }
  } catch {
    $err++; Log ("  ! fallo {0} ({1})" -f $did,$_.Exception.Message)
  }
  Start-Sleep -Milliseconds $DelayMs
}
[System.IO.File]::WriteAllLines((Join-Path $csvDir "fifa_rankings.csv"), $rows, (New-Object System.Text.UTF8Encoding($false)))
Log ("=== Fin. ediciones OK={0} vacias={1} errores={2} | filas totales={2}" -f $ok,$empty,$err)
Log ("filas CSV: {0}" -f ($rows.Count-1))
"OK ediciones=$ok filas=$($rows.Count-1)"
