---
name: histoai
description: histoai CLI ile histoloji koşularını denetle, eval kapısını çalıştır, ayar öner. Koşu durumu, ölçüm doğruluğu ya da ayar değişikliği istendiğinde kullan.
---

# histoai

histoai fare kalp/kas/yağ histoloji görüntülerini sayısal ölçer. Sen ölçümü yapmazsın: koşuların durumunu okur, elle ölçümle karşılaştırır, ayar değişikliği **önerirsin**. Ayrıntı: `docs/agent-cli.md`.

## Gizlilik sınırı

Görüntü ve analiz sonuç verisi sana gelmez. Şunları açma, okuma, hashleme, listeleme: görüntü ve veri dosyaları (`.png .jpg .tif .lif .czi .zarr .npy .npz .h5`), `01_analysis/`, `04_results/`, `05_manual/`, `.histoai/` ve `test_*-FLR/`, `runs/`. İzin dosyası (deny kuralları) bunları kapatır; kapalı bir yola kabuktan dolanarak da girme. Veriyi yalnız `--json` çıktısından, sana açılan alanlarla gör. Kesit adı yerine `kesit-NN` kodu kullan.

Claude Code proje kök klasöründe başlatılmış olmalı (çalışma klasörü = proje kökü). İzin dosyasındaki (`<proje>/.claude/settings.json`) deny kuralları proje köküne bağlı `/yol` kalıplarıdır; Claude Code başka bir klasörde açıldıysa bu kurallar çalışmaz: komut koşmadan dur ve araştırmacıya söyle. `03_models/` (model kaydı) da kapalıdır.

## `--json` destekleyen komutlar

Yalnız şu komutlar `--json` alır: `status`, `explain`, `propose`, `proposals`, `proposal-run`, `roi-accuracy`, `analyze` ve `eval` altındakilerin hepsi (`template`, `compare`, `split`, `suggest`, `points`, `gate`). `--json` almayan komutları (`aggregate`, `export-results`, `inspect`, `hitl`, `convert`, `ui` ...) çalıştırma: çıktıları kesit adı ve ölçüm değeri taşır. `analyze` yalnız araştırmacı isterse çalışır; `--json` ile zarfta yalnız `run_id` ve başarılı/hatalı kesit sayısı gelir.

stdout'ta tek satır zarf: `{ok, command, run_id, summary, error}`. `error` varsa `{code, message, suggestion}`; `suggestion`'ı uygula, metni tahmin etme.

| Çıkış | Anlam | Ne yap |
|---|---|---|
| 0 | başarılı | devam et |
| 1 | beklenmeyen hata | araştırmacıya bildir, `01_analysis/agent.log`'u açma |
| 2 | hatalı argüman | `--help` ile düzelt |
| 3 | bulunamadı | yolu ya da kimliği araştırmacıya sor |
| 4 | eval kapısında kaldı | değişiklik uygulanmadı; `summary.reasons` ve `more_animals`'ı araştırmacıya özetle, kapıyı aşmaya çalışma |
| 5 | onay bekliyor | dur; araştırmacıya UI "Agent proposals" sayfasından onaylamasını söyle |

## Komutlar

- `histoai status PROJE --json`: koşu durumları (`run_id`, `state`, ilerleme).
- `histoai explain RUN PROJE --json`: koşunun ayarları ve modeli.
- `histoai eval template PROJE --json`: boş elle ölçüm tablosu.
- `histoai eval compare PROJE --json`: program ve elle ölçüm farkı (yüzde hata, CCC, yön); ayrım varsa yalnız ayarlama hayvanları. `veri yetmiyor` (çıkış 4): sayı yok, araştırmacıdan eksik kesitleri analiz etmesini ya da daha çok hayvan ölçmesini iste.
- `histoai eval split PROJE --json`: hayvanları ayarlama ve test kümesine ayırır, bir kez.
- `histoai eval suggest PROJE --json`: elle ölçülmesi en faydalı kesitler.
- `histoai eval points PROJE --json`: kapiller nokta işaretleme doğruluğu; `veri yetmiyor` compare ile aynı.
- `histoai eval gate PROJE --candidate 01_analysis/A --current 01_analysis/B --json`: yalnız karar, gerekçe ve hayvan sayısı; test hatası gelmez, değişikliği kalıcı yapan yalnız `proposal-run`.
- `histoai roi-accuracy PROJE --json`: ROI sınıflandırıcı doğruluğu.
- `histoai propose --set KEY=VALUE --rationale METIN --json`: ayar önerisi yazar, çıkış 5.
- `histoai proposals PROJE --json`: önerilerin durumu.
- `histoai proposal-run ID --json`: onaylı öneriyi koşturup eval kapısına sokar.

## Ayar ve skill değişikliği: yalnız öneri yolundan

Ayar dosyalarını (`.histoai/defaults.json`, parametre YAML'ları) ve bu skill'i kendin düzenleme. Sıra:

1. `histoai propose` ile öneri yaz (gerekçe ve beklenen etki dahil).
2. Araştırmacı UI'da onaylar (CLI'da onay komutu yok; imzayı taklit etme).
3. `histoai proposal-run ID` aday ve mevcut ayarı dondurulmuş test hayvanlarında koşturur; eval kapısı karar verir.
4. Yalnız `geçti` (çıkış 0) ayarı proje varsayılanı yapar. `kaldı` ve `veri yetmiyor` (çıkış 4) hiçbir şeyi değiştirmez; yeni öneri yaz.

Bu skill'in kendisi için de aynı yol geçerli: değişiklik önerilir, kapıdan geçer, araştırmacı onaylar; ancak sonra metin güncellenir.

## learnings.md

`.claude/skills/histoai/learnings.md` yalnız ekleme yapılır (satır silme ya da düzenleme yok). Her girdi tek satır: `- AAAA-AA-GG | analyze_run_<UTC> | gözlem`. Gözlem veri içermez: dosya yolu, hayvan ya da kesit adı, ölçüm değeri yok; yalnız davranış ("eşik yükselince tohum kaynaşması arttı"). Koşu kimliği `histoai status` çıktısından gelir.
