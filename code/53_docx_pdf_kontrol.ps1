# 53_docx_pdf_kontrol.ps1: AMF_manuscript.docx'i Word'de açıp PDF kontrol kopyası üretir (yalnız görsel denetim için)
$M = Join-Path (Split-Path (Split-Path $PSScriptRoot)) "makale"
$docx = Join-Path $M "AMF_manuscript.docx"; $pdf = Join-Path $M "AMF_manuscript_kontrol.pdf"; $log = Join-Path $M "word_donusum.log"
function L($m) { Add-Content $log ((Get-Date -Format "HH:mm:ss") + " " + $m) -Encoding utf8 }
Set-Content $log "" -Encoding utf8
$w = New-Object -ComObject Word.Application; $w.Visible = $false; $w.DisplayAlerts = 0; L "word acildi"
try {
  $d = $w.Documents.Open($docx, $false, $true, $false); L "docx acildi"
  $d.ExportAsFixedFormat($pdf, 17); L "pdf yazildi"
  L ("sayfa " + $d.ComputeStatistics(2) + " kelime " + $d.ComputeStatistics(0) + " tablo " + $d.Tables.Count + " resim " + $d.InlineShapes.Count)
  $d.Close($false)
} catch { L ("HATA: " + $_.Exception.Message) } finally { $w.Quit(); L "word kapandi" }
