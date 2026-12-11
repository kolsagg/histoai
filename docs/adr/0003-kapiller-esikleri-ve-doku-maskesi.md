# Kapiller eşikleri: 2 µm temas, 14 µm damar sınırı, doku maskesi

Durum: accepted (2026-12-11, araştırmacı onayı)

`src/histoai/plugins/wga_ib4/params.py` içinde:
- `capillary_cm_contact_um` = 2.0: sayılan bir kapiller, kenarı şekil süzgecinden geçmiş bir kardiyomiyosite en çok 2 µm yakınsa kapiller:CM oranına girer (kenar-kenar temas, HeartJ kuralı).
- `max_equivalent_diameter_um` = 14.0: kapiller / büyük damar ayrımı (Q-VAT fikri). Damar çapı dışbükey zarfın iç dairesidir, böylece açık endotel yayları lümeniyle sayılır; bu çapı aşan bileşenler ve nesneler dışlanır.
- `TissueMaskParams`: doku maskesi kenar ve yırtık hücrelerini dışlar (`min_cell_tissue_frac` = 0.5, yani alanının yarıdan azı dokuda olan Cellpose nesneleri çıkarılır).

Bağlam: araştırmacının onayı bekleniyor (Q7). Emre önerileri benimsedi (2026-12-11). Değerler sentetik veride doğrulandı; gerçek görüntüde araştırmacının denemesi bekliyor, sonuca göre değişebilir.

Sonuç: bu eşikler `Kapiller teması (2 µm kuralı)` ve `Büyük damar` terimlerinin (GLOSSARY.md) sayısal karşılığıdır.
