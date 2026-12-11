# Kabuk erişimli ajanın kalan riski şimdilik kabul edilir

Durum: accepted (2026-12-11, araştırmacı onayı)

`docs/agent-cli.md` "Kalan risk" paragrafı: izin dosyası yalnız ajanın dosya araçlarını (Read/Edit) kapatır. Kabuk erişimi olan bir ajan (a) hazırladığı numune tablosu ya da hayvan alt kümesiyle `histoai analyze` koşturup iki tam koşunun farkından tek hayvan ya da kesit değerini çıkarabilir (fark saldırısı), (b) sahte bir proje klasörü kurup gerçek elle ölçüm ve program dosyalarını kopyalayarak eval'i ona yöneltebilir. Bunları ancak ajanı ayrı bir OS kullanıcısında ya da kum havuzunda (sandbox) çalıştırmak tam olarak kapatır.

Karar: bu risk şimdilik kabul edilir. Koşul: ajan yalnız proje kökünde başlatılır (izin dosyasının `/yol` kuralları proje köküne bağlıdır) ve ham görüntüler proje klasörünün dışında durur.

Bağlam: araştırmacının onayı bekleniyor (Q7). Emre önerileri benimsedi (2026-12-11).

Reddedilen seçenek: ayrı OS kullanıcısı ya da sandbox. Kurulum maliyeti şimdilik yüksek.

Tekrar değerlendirme tetikleyicisi: ajan gözetimsiz koşturulacaksa bu karar yeniden açılır.
