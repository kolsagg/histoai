# Glossary
Kullanıcı ile ajan arasındaki ortak alan dili. Yalnız alan terimleri; uygulama ayrıntısı yok.

**CSA (kesit alanı)**:
Bir hücrenin (kardiyomiyosit, kas lifi, adiposit) kesitteki alanı, µm² olarak. Programın temel ölçümlerinden biri.
_Avoid_: hücre boyutu, hücre büyüklüğü

**Kardiyomiyosit**:
Kalp kası hücresi. WGA ile zarı boyanır; enine kesitte yuvarlak profil olarak ölçülür.
_Avoid_: kalp hücresi, miyosit

**Kapiller yoğunluk**:
Kapiller sayısının ilgili doku alanına (mm²) bölünmesi. IB4 ile boyanan kapillerlerden hesaplanır.
_Avoid_: kapiller sayısı (sayı yoğunluk değildir)

**Kapiller:CM oranı**:
Aynı alandaki kapiller sayısının kardiyomiyosit profili sayısına oranı.
_Avoid_: kapiller/miyosit oranı

**Kesit (section)**:
Bir hayvanın bir organından alınmış tek doku kesiti; analizin ve örnek tablosunun satır birimi.
_Avoid_: dilim, slayt

**Hayvan (animal)**:
İstatistiksel birim. Kesit değerleri hayvan başına birleştirilir; genotip ve koşul hayvana aittir.
_Avoid_: denek, fare (tek tek kesit anlamında)

**Karo (tile)**:
Büyük birleştirilmiş görüntünün analiz için bölünen örtüşmeli parçası.
_Avoid_: parça, yama

**ROI kapısı (Smart ROI gate)**:
WGA/IB4'te hangi karoların analize gireceğine karar veren adım (enine kesit mi, artefakt mı). Şu an yerel bir görsel LLM ve kullanıcının onay/ret hafızasıyla çalışır.
_Avoid_: karo filtresi, Qwen kapısı

**Enine kesit**:
Kas liflerinin uzunlamasına değil çapraz kesildiği bölge; CSA yalnız burada anlamlıdır. Uzunlamasına bölgeler şekil filtreleriyle dışlanır.
_Avoid_: kesit (section ile karışır), yuvarlak hücre alanı

**İnterstisyel fibrozis**:
Damar çevresi dışındaki dokuda biriken kolajen; Sirius Red ile toplam doku alanına yüzde olarak ölçülür.
_Avoid_: fibroz (tek başına; toplam ve perivasküler de var)

**Elle ölçüm (ground truth)**:
Arkadaşın elle ölçtüğü doğru değerler; programın çıktısıyla karşılaştırılacak referans. Verinin biçimi henüz bilinmiyor (Q13).
_Avoid_: altın standart, etiket

**Anonim kesit kodu (`kesit-NN`)**:
Ajana bir kesitten söz edilmesi gerektiğinde gerçek ad yerine giden kod; NN, kesitin o koşudaki sırasıdır (1'den başlar). Kodun gerçek kesitle eşleşmesi yalnız yerelde, arayüzde görülür.
_Avoid_: kesit adı, numune kodu

**Bland-Altman (sapma)**:
Programın ölçümüyle elle ölçüm arasındaki farkların ortalaması (program eksi elle). Pozitifse program fazla, negatifse az ölçüyor. Yöntem: Bland & Altman 1986.
_Avoid_: hata (tek başına), ofset

**Uyum aralığı (limits of agreement)**:
Kesitlerin %95'inde program ile elle ölçüm arasındaki farkın düşmesi beklenen aralık: sapma ± 1,96 × farkların standart sapması. Dar aralık, tek tek kesitlerde de uyum demektir.
_Avoid_: güven aralığı (o ortalamanın belirsizliğidir)

**CCC (Lin uyum korelasyon katsayısı)**:
İki ölçümün aynı değeri verip vermediğini 0 ile 1 arasında ölçer (1 = birebir aynı). Korelasyondan farkı: sabit %30 fazla ölçen bir araç yüksek korelasyon alır ama CCC'si düşük kalır. Yöntem: Lin 1989.
_Avoid_: korelasyon (r), uyum yüzdesi
