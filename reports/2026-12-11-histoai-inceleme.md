---
title: histoai kod incelemesi ve skill hazırlık araştırması
created: 2026-12-11
kaynak: Mac'te çalışan sürüm (Downloads/histoai_mac_full_2026-12-11, baseline/mac-2026-12-11 dalı, 186ee67) + eski masaüstü kopyası
yöntem: 4 salt okunur alt ajan (mimari, algoritma, hata avı, sürüm farkı); testler çalıştırılmadı (bağımlılıklar kurulu değil)
---

# histoai incelemesi (2026-12-11)

## Program ne yapıyor
- Fare HFpEF çalışması (WT vs Musclin-KO, Chow/Sham vs HFpEF): kalp, quadriceps, yağ dokusu kesitlerini ölçer.
- Girdi: Leica `.lif` (bioio-lif, sonra readlif) ve OME-TIFF. Z varsa max projeksiyon, yalnız T=0. Piksel boyutu tahmin edilmez, yoksa hata.
- Akış: `inspect` → sample sheet → okuma → kanal eşleme → karolama (halo ile, nesne merkezine göre tek sayım) → eklenti → QC görselleri → `sections.*` → `animals.*` (havuzlanmış oranlar) → `aggregate` (master tablo, Prism CSV, Spearman/Pearson + BH-FDR) → provenance JSON.
- Arayüz: `histoai` CLI, Streamlit UI (`histoai ui`), napari widget'ları.

| Eklenti | Doku | Çıktı | Yöntem |
|---|---|---|---|
| `wga_ib4` | kalp (cryo, 3 kanal floresan) | kardiyomiyosit CSA, kapiller yoğunluk/mm², kapiller:CM oranı, çekirdek, WGA fibrozu | klasik eşik + h-maxima watershed (veya Cellpose), şekil filtreleri, IB4 top-hat + halka dedektörü |
| `sirius_red` | kalp | toplam/interstisyel/perivasküler fibroz % | OD, Macenko renk ayrıştırma, normalizasyon, 0.4 eşik |
| `laminin_csa` | quad | lif CSA, min çap, boyut dağılımı | WGA segmenter laminin sinyalinde |
| `adipocyte_area` | yağ (H&E) | adiposit alanı, yoğunluk | OD toplamı + aynı segmenter |

## LLM nerede
- Eski masaüstü kopyasında yok. Mac'te çalışan sürümde VAR: `src/histoai/smart_roi.py` Ollama üzerinden `qwen3-vl:8b` görsel modelini çağırıyor (`OllamaVisionReferee`, `/api/chat`).
- Görevi: WGA/IB4'te hangi karoların analiz edileceğine karar veren "Smart ROI gate" (enine kesit mi, artefakt mı). `use_smart_roi` ve `use_vision_referee` varsayılan True (`plugins/wga_ib4/params.py:174-195`, `plugin.py:262`, `roi_gate.py:238-250`).
- Yalnız %45+ doku içeren karolar puanlanır; bölümün karolarının %60'ından fazlası reddedilecekse kapı yok sayılır. Ollama kapalıysa yalnız `roi_memory.json` (kullanıcının onay/ret öğrettiği karolar) kullanılır.
- Kapatma: `HISTOAI_SMART_ROI=off`, `HISTOAI_NO_OLLAMA`, UI düğmesi.

## Bulgular (Mac sürümünde hâlâ geçerli olanlar)
Statik inceleme; hiçbiri çalıştırılarak doğrulanmadı.

| Kod | Önem | Sorun | Yer |
|---|---|---|---|
| F1 | yüksek | CSA üst sınırı 1200 µm²: hipertrofik hücreler atılıyor, HFpEF etkisi küçülüyor | `wga_ib4/params.py`, `plugin.py:104` |
| F2 | yüksek | eşik kalibrasyonu merkez + 3 rastgele karodan, doku kontrolü yok; kapının reddettiği karolar da eşiği belirliyor | `core/tiling.py:73-83`, `plugin.py:260` |
| F3 | orta-yüksek | segmenter'da doku kontrolü yok; kapı yalnız kısmen örtüyor | `segment.py:221-241`, `roi_gate.py:226-227` |
| F7 | orta | DAPI varken sıfır nesneli kesitte KeyError | `wga_ib4/plugin.py:350` |
| F6 | orta | bir kesit hata verirse tüm koşunun toplu çıktısı yazılmıyor | `core/engine.py` (eski sürümde 87-114) |
| F8 | orta | UI'dan cpsam eğitiminde lr 0.1 (≈1e-5 olmalı); bozuk model `latest` olur | `hitl/train.py:30`, `ui/core.py:840` |
| F9 | orta-düşük | karo sınırları: Cellpose her karoyu ayrı normalize ediyor | `core/tiling.py`, `hitl/cellpose_backend.py:76-90` |
| C2 | orta | piksel eni/boyu farklıysa alanlar yanlış (yalnız `x_um`) | `wga_ib4/plugin.py:210,245,488` |
| C4 | orta | eval'de etiket boşlukları fazladan tahmin sayılıyor; klasik yöntem kötü görünüyor | `hitl/metrics.py:15` |
| C6 | düşük | sayısal eşik `threshold_scale`'i yok sayıyor | `segment.py:207-208,216` |
| C7 | orta | piksel cinsinden sabitler (`disk(1)`, 3 px) çözünürlüğe bağlı | `segment.py:229,350,401` |
| C13 | orta | kapiller:CM oranının paydası şekle bakmadan sayılıyor | `wga_ib4/plugin.py:289-290,427` |
| C17 | orta | `latest` = en yüksek sürüm, en iyi değil | `hitl/registry.py:232` |
| C1 | yüksek (Sirius) | sabit renk vektörleri ve 0.4 eşik, laboratuvara kalibre değil | `core/color.py:112-116`, `sirius_red/params.py` |
| C8 | şüpheli (Sirius) | normalizasyon düşük fibrozlu kesitte arka planı kolajen sayabilir | `sirius_red/plugin.py:160-170` |
| C15 | orta (H&E) | adipositte sabit 245 beyaz seviyesi | `adipocyte_area/__init__.py:80` |

Testler yalnız programın kendi sentetik görüntüleriyle; gerçek preparat doğruluğunu göstermiyor (README "To verify on real Leica files" bölümü de bunu söylüyor).

## Kullanıcı (araştırmacı) cevapları
- Son kullanım: WGA/IB4, kalp cryo kesiti. Sorun: CSA'da yanlış hücre seçimi, kapiller sayımında hata.
- Boyalar: WGA/IB4, Sirius Red, laminin, H&E; öncelik laminin hariç diğerleri.
- Elle ölçülmüş doğru değerler var (biçimi soruldu, bekleniyor).
- Dosya: `.lif`, karo tarama sonrası birleştirilmiş katman, Z yok, 3 kanal floresan.
- Makine: Mac (Apple Silicon).
- Kod değişikliği: yapılabilir, ama önce sebebiyle birlikte sorulacak.
- Görüntüler Claude'a gösterilemez.

## Kararlar
- Alındı: çalışma kopyası `~/dev/histoai`, dal `baseline/mac-2026-12-11`; orijinal klasörlere dokunulmaz; `test_*-FLR/` veri klasörü kopyalanmaz.
- Alındı: Claude görüntü görmeyecek. Skill'in öz-değerlendirmesi Mac'te yerel hesaplanan uyum puanlarına (program çıktısı vs elle ölçüm) dayanacak.
- Açık: Qwen-VL kapısının yerine ne gelecek (yerel şekil istatistiği sınıflandırıcısı / Qwen kalsın / istisna izni).
- Açık: Claude'a hangi sayısal veri gidebilir (yalnız puan / kesit ortalaması / hücre tablosu).
