# 51_word_cikti.ps1: makale/word_ara.html -> makale/AMF_manuscript.docx (+ PDF kontrol kopyası) — Word COM, adım kaydıyla
$M = Join-Path (Split-Path (Split-Path $PSScriptRoot)) "makale"
$html = Join-Path $M "word_ara.html"; $docx = Join-Path $M "AMF_manuscript.docx"; $pdf = Join-Path $M "AMF_manuscript_kontrol.pdf"
$log = Join-Path $M "word_donusum.log"; Set-Content $log "" -Encoding utf8
function L($m) { Add-Content $log ((Get-Date -Format "HH:mm:ss") + " " + $m) -Encoding utf8 }
$w = New-Object -ComObject Word.Application; $w.Visible = $false; $w.DisplayAlerts = 0; L "word açıldı"
try {
  $w.Options.UpdateLinksAtOpen = $false
  $d = $w.Documents.Open($html, $false, $false, $false); L "html açıldı"
  $d.ActiveWindow.View.Type = 3; L "sayfa düzeni"
  $i = 0
  foreach ($s in @($d.InlineShapes)) { $i++; if ($s.LinkFormat -ne $null) { $s.LinkFormat.SavePictureWithDocument = $true; $s.LinkFormat.BreakLink() }; L "resim $i gömüldü" }
  $ps = $d.PageSetup; $ps.PaperSize = 7; $ps.TopMargin = 72; $ps.BottomMargin = 72; $ps.LeftMargin = 72; $ps.RightMargin = 72; L "sayfa ayarı"
  $j = 0
  foreach ($t in @($d.Tables)) { $j++; $t.PreferredWidthType = 2; $t.PreferredWidth = 100 }; L "tablolar %100 genişlik ($j)"
  $d.SaveAs2($docx, 16); L "docx kaydedildi"
  $d.SaveAs2($pdf, 17); L "pdf kaydedildi"
  L ("sayfa " + $d.ComputeStatistics(2) + " tablo " + $d.Tables.Count + " resim " + $d.InlineShapes.Count)
  $d.Close($false)
} catch { L ("HATA: " + $_.Exception.Message) } finally { $w.Quit(); L "word kapandı" }
