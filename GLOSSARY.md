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
Aynı alandaki kapiller sayısının kardiyomiyosit profili sayısına oranı. Paydada yalnız şekil filtrelerinden geçen profiller vardır; her kapiller kenarı 2 µm içindeki profillere eşit paylaşılır ve paya yalnız bu profillere düşen kısım girer.
_Avoid_: kapiller/miyosit oranı

**Kapiller teması (2 µm kuralı)**:
Bir kapiller bir kardiyomiyosite ancak ikisinin kenarları arası en fazla 2 µm ise aittir (HeartJ).
_Avoid_: komşu kapiller, en yakın kapiller

**Büyük damar**:
Çapı 14 µm'yi aşan damar (arteriyol, venül); kapiller sayılmaz. Çap, açık lümen de dolu sayılarak ölçülür (Q-VAT ayrımı).
_Avoid_: büyük kapiller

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
Ajana bir kesitten söz edilmesi gerektiğinde gerçek ad yerine giden kod; NN, projenin numune listesindeki sıralı benzersiz (hayvan, kesit) çiftlerinde kesitin sırasıdır (1'den başlar); status, suggest ve eval raporu aynı kesite aynı kodu verir. Numune listesi yoksa program tablosundan numaralanır. Kodun gerçek kesitle eşleşmesi yalnız yerelde, arayüzde görülür.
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

**Dondurulmuş hayvan ayrımı (ayarlama / test kümesi)**:
Elle ölçülmüş hayvanların bir kez ayarlama ve test kümelerine bölünmesi (`05_manual/split.json`). Bir hayvanın bütün kesitleri aynı kümededir; atama sonradan hiç değişmez, sonradan gelen hayvan kimliğine göre sabit kuralla eklenir. Test kümesi ayar aramasında kullanılmaz, yalnız kapıda.
_Avoid_: train/test bölmesi (kesit bazında), rastgele ayrım (her çağrıda değişen)

**Eval kapısı (geçti / kaldı / veri yetmiyor)**:
Bir değişikliğin (aday) kalıcı olup olmayacağına karar veren karşılaştırma: aday ile mevcut sonuç aynı test kesitlerinde elle ölçüme göre yarışır. Geçti: en az bir ölçümde iyileşme gürültü payından büyük ve hiçbir yerde kötüleşme yok. Kaldı: bir ölçümde ya da eski onaylı sette kötüleşme var, ya da aday kesit düşürmüş. Veri yetmiyor: hayvan az ya da fark gürültü payı içinde; kaç hayvan/kesit daha gerektiğini söyler.
_Avoid_: ROI kapısı (karo seçen ayrı bir şey)

**Fark saldırısı**:
İki toplam sonucun (ör. bir kesit eksik ve tam) farkından tek bir kesitin ya da hayvanın değerini çıkarmak. Bu yüzden eval sayıları ancak bütün uygun kesitler tek bir koşuda eşleşince ve en az 6 hayvan varken verir; değilse "veri yetmiyor".
_Avoid_: sızıntı (genel; bu belirli yol)

**Eşli bootstrap**:
Aynı hayvanlarda aday ve mevcut hatanın farkını alıp hayvanları yerine koyarak binlerce kez yeniden seçerek farkın ne kadar oynadığını ölçme yöntemi. "Eşli": her hayvan kendi farkıyla girer, hayvanlar arası doğal farklar sonucu bozmaz. Kapı studentize türünü (bootstrap-t) kullanır; az hayvanda düz yüzdelik türü gürültüyü iyileşme sanıyor.
_Avoid_: permütasyon testi, kesit bazında bootstrap

**Güven aralığı**:
Bir ortalamanın (burada: aday eksi mevcut hata farkının) gerçek değerinin büyük olasılıkla düştüğü aralık. Tamamı sıfırın altındaysa iyileşme, üstündeyse kötüleşme kesindir; sıfırı kapsıyorsa veri karar için yetmiyor.
_Avoid_: uyum aralığı (o tek tek kesitlerin farkının yayılımıdır)

**Tekrar farkı (başarı çıtası)**:
Araştırmacının aynı kesiti iki kez ölçtüğünde iki ölçümü arasındaki yüzde fark, ölçüm başına ortalaması. Kapı bu kadarlık hatayı saymaz: programdan araştırmacının kendisinden daha tutarlı olması beklenmez.
_Avoid_: tolerans (tek başına)

**Eski onaylı set**:
Daha önce kapıdan geçmiş bir değişikliğin sınandığı test kesitleri (`05_manual/gate_sets.json`). Sonraki adaylar bu setlerin hiçbirinde kötüleşemez: bir yer düzelirken başka bir yer bozulmasın.
_Avoid_: referans set, regresyon seti

**Proje varsayılan ayarı**:
Bir projede analizin kullandığı ayar: eklentinin kendi varsayılanı, üstüne kapıdan geçmiş önerilerin farkı (`.histoai/defaults.json`). Elle verilen ayar dosyası bunun da üstüne yazar. Değişiklikleri öneri kimliği ve kapı sonucuyla kayıtlıdır.
_Avoid_: varsayılan ayar (tek başına; eklenti varsayılanıyla karışır)

**Aday koşu**:
Onaylı bir önerinin, test hayvanlarında şu anki proje varsayılanıyla yan yana koşturulması; iki sonuç eval kapısında yarışır. Geçerse öneri proje varsayılanı olur, kalırsa eski ayar aynen kalır ve öneri "kapıda kaldı" olur.
_Avoid_: deneme koşusu

**Onay imzası**:
UI'da verilen onay/ret kararının, proje klasörü dışında duran gizli bir anahtarla mühürlenmesi (HMAC). Öneri dosyası sonradan elle değişir ya da onay uydurulursa mühür tutmaz ve öneri koşturulmaz.
_Avoid_: onay bayrağı

**Kapıdan geçen model (best)**:
Projenin model kaydında (`03_models`) eval kapısından en son geçen model sürümü; ayar verilmezse analiz bunu kullanır. İşaretçisi (`best.json`) onay anahtarıyla mühürlüdür; mühürsüz ya da değişmiş işaretçi yok sayılır ve analiz yerleşik modele (cyto3) döner.
_Avoid_: en iyi model (kapıdan bağımsız sıralama sanılır), latest
