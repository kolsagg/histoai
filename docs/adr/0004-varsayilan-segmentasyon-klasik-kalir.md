# Varsayılan segmentasyon klasik kalır; Cellpose yalnız seçilince

Durum: accepted (2026-12-11, araştırmacı onayı)

Varsayılan segmentasyon arka ucu `classical` kalır. Cellpose yalnız açıkça seçilirse (`--backend cellpose`, `--model`, ayar `segmentation.backend`) kullanılır. Cellpose seçilip `segmentation.cellpose_model` verilmezse analiz kayıt defterindeki kapıdan geçmiş imzalı `best` sürümü kullanır (sabit `vNNN` olarak koşu kaydına yazılır); `best` yoksa ya da imzası tutmazsa yerleşik `cyto3` kullanılır. Açık model değeri her zaman önceliklidir (`docs/agent-cli.md`, model kaydı bölümü).

Bağlam: araştırmacının onayı bekleniyor (Q7). Emre önerileri benimsedi (2026-12-11).

Tekrar değerlendirme: bir Cellpose modeli araştırmacının verisinde eval kapısından geçince varsayılan yeniden düşünülür.
