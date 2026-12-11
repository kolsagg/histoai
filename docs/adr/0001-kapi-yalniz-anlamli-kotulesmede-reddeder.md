# Eval kapısı yalnız istatistiksel olarak anlamlı kötüleşmede reddeder

Durum: accepted (2026-12-11, araştırmacı onayı)

Eval kapısı (`src/histoai/eval/gate.py`) bir ölçümde `kaldı` kararını yalnız hayvanlar üzerinde eşli bootstrap güven aralığının alt ucu 0'ın üstündeyse verir (`change = "worse"` iff `lo > 0`; aralık düzeyi Bonferroni ile ölçüm sayısına bölünür, modül açıklaması ve `_alpha`). Nokta tahmindeki küçük kötüleşme kapıyı reddettirmez. Aralık sıfırı kapsıyorsa karar `veri yetmiyor` olur. Gerekçe: az hayvanla gürültü her değişikliği engeller; nokta tahminde her kötüleşmede ret, kapıyı pratikte hiçbir adayın geçemeyeceği bir eşiğe çevirir.

Bağlam: araştırmacının onayı bekleniyor (Q7). Emre önerileri benimsedi (2026-12-11).

Reddedilen seçenek: nokta tahmindeki her kötüleşmede ret. Az hayvanda gürültüyü gerçek kötüleşme sayar ve güvenilir hiçbir iyileştirmeyi geçirmez.

Sonuç: gerçek ama küçük bir kötüleşme az hayvanla gözden kaçabilir; kapı bunu `veri yetmiyor` ve `more_animals` ile bildirir, eski onaylı setler (`05_manual/gate_sets.json`) kayıtlı setlerde kötüleşmeyi ayrıca denetler. Davranış `docs/agent-cli.md` "eval gate" bölümünde de anlatılır.
