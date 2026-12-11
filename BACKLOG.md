# Backlog
Started and unfinished. Append before stopping mid-task. Move finished items to DONE.md.

Format:
## <date> <task>
- Done:
- Remaining:
- Where: <files/branch>

## 2026-12-11 Rapor güncellemesi
- Done: reports/2026-12-11-histoai-inceleme.md ilk inceleme bulgularıyla commit edildi.
- Remaining: rapora araç araştırması (JavaCyte, HeartJ, Q-VAT, HistoQC, Cellpose 2.0), ajan CLI araştırması, eval yöntemi (Bland-Altman, CCC, bootstrap kapı), F16, O1 kararı, B1 gizlilik kararı (gerekçe: sonuçlar yayımlanmamış makaleye girecek) ve Windows test başlangıç durumu (3 yol ayracı hatası, tam koşu ~11 dk) eklenecek. Kaynak: spec #1 ve ilk oturum dökümü.
- Where: reports/2026-12-11-histoai-inceleme.md

## 2026-12-11 Spec #1 uygulaması (implement-spec)
- Done: entegrasyon dalı `spec-1-entegrasyon` açıldı. 1. tur paralel şeritler başladı: #2, #3, #4, #12, #15, #16, #17 (worktree'ler `C:/Users/emrekolunsag/dev/histoai-wt/<şerit>`, dallar `lane/<şerit>`).
- Remaining: şeritleri entegrasyon dalına birleştir; sonra #5 (#3 sonrası), #9, #18, #13 (#12 sonrası), #14, #6, #7, #8, #10, #11, #19, #20; en sonda code-review, issue kapatma, worktree temizliği. main'e birleştirme arkadaşın Q7 onayını bekler.
- Where: dal spec-1-entegrasyon; ortak şerit kuralları scratchpad/spec1/COMMON.md
