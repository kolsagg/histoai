# Notes

## Dump (raw, screen by screen)
- Program amacı: fare HFpEF çalışması (Heart, Quad, Adipose) için Leica `.lif` görüntülerinden kesit bazında ölçüm, sonra hayvan bazında tablolar. Boyalar: WGA/IB4 (kardiyomiyosit CSA, kapiller yoğunluk), Sirius Red (fibroz), laminin (lif CSA), H&E (adiposit alanı). Çıktılar: Prism tabloları, organlar arası korelasyon.
- Arkadaş programı Apple Silicon Mac'te çalıştırıyor.
- Veri: Leica `.lif`, karo taraması sonrası birleştirilmiş (merged) katman, Z yok, 3 floresan kanal.
- Öncelik sırası: WGA/IB4, Sirius Red, H&E; laminin en sona.
- Şikayet: CSA seçimi üç yönden de yanlış (kaçan hücreler, hücre olmayanların sayılması, yanlış sınırlar). Kapiller sayımı hem fazla hem eksik, her koşuda farklı şekilde.
- Mac sürümü WGA/IB4'te karo kapısı olarak yerel bir görsel LLM çağırıyor (Ollama `qwen3-vl:8b`, `src/histoai/smart_roi.py`). Bu kapı güvenilir değil.
- Karar D1: çalışma kopyası `~/dev/histoai`.
- Karar D2: özel GitHub reposu (kolsagg/histoai).
- Seçenek O1 (seçildi): Qwen kapısını, kullanıcının onay/ret tıklamalarından (`roi_memory.json`) eğitilen küçük yerel bir sınıflandırıcıyla değiştir. Yeni yön: ajanın kullanabildiği CLI (Claude çalıştırır, yalnız sayıları görür) + arkadaşın gözden geçirdiği yerel arayüz + elle ölçümlere karşı düzgün bir eval sistemi.
- Planlanan fazlar: P1 eval, P2 hata düzeltmeleri, P3 O1 sınıflandırıcı, P4 ajan CLI (`--json`, çıkış kodları, status/explain, propose), P5 arayüz sayfaları, P6 küçük skill + learnings.md.
- Q7 cevabı: kod değişikliği yapılabilir, ama önce arkadaşa neden değiştirildiği açıklanır ve onay alınır.
- Görüntüler Claude'a gösterilemez; ajan yalnız sayıları görür.
- İnceleme raporu: reports/2026-12-11-histoai-inceleme.md

## Open questions
- Q13 Elle ölçüm verisinin sütun başlıkları neler? (Veri henüz yok, arkadaş gönderecek.)
- Q14 Hedeflerin bitti ölçütleri neler? (Arkadaş/Emre belirleyecek.)
