# Architecture
How the system is built now. Rewrite in place in the same change that alters it. The why of hard choices lives in docs/adr/; link it, do not repeat it.

Kaynak: README.md, pyproject.toml ve `src/histoai/` yerleşimi. "(koddan çıkarıldı)" işaretli satırlar kod düzeninden çıkarıldı, doğrulanmadı.

## Overview
Leica LAS X `.lif` dosyalarından kesit bazında histoloji ölçümü yapan ve hayvan bazında tablolara toplayan yerel bir Python programı. Arkadaşın Apple Silicon Mac'inde çalışır; görüntüler disk üzerinde yerinde okunur, hiçbir yere yüklenmez. Kullanım: CLI `histoai` (typer) ve yerel Streamlit arayüzü (`histoai ui`).

## Components
| Component | Responsibility | Tech | Talks to |
|-----------|----------------|------|----------|
| `io/` | `.lif` okuyucu adaptörleri (bioio-lif birincil, readlif yedek), OME-TIFF, kanal eşleme, mozaik birleştirme, OME-Zarr dışa aktarma | bioio, readlif, tifffile, dask, zarr | `metadata/`, `core/` |
| `metadata/` | `SampleSheet` / `SampleRecord` (CSV/YAML), hayvan ve kesit doğrulaması | pydantic | `core/engine` |
| `core/` | ayarlar, cihaz seçimi (MPS/CUDA/CPU), provenance (koşu kaydı), karolama (`tiling.py`), motor (`engine.py`), renk matematiği (`color.py`) | numpy, scipy, dask | `plugins/`, `qc/` |
| `plugins/` | boya başına analiz: `wga_ib4`, `sirius_red`, `laminin_csa`, `adipocyte_area`; kayıt defteri `registry.py`, ortak mozaik tabanı `mosaic_base.py` | scikit-image, isteğe bağlı Cellpose | `core/engine`, `smart_roi` |
| `plugins/wga_ib4/roi_gate.py` + `smart_roi.py` | ROI kapısı: karoyu analize alıp almamaya karar verir; yerel scikit-learn sınıflandırıcı (`roi_classifier.py`, `roi_memory.json` tıklamalarından; az etikette kural tabanlı) | scikit-learn | `plugins/wga_ib4` |
| `plugins/wga_ib4/tissue.py` | doku maskesi: yumuşatılmış WGA, membranlardan 1-4 µm içerideki hücre içi düzeyin `glass_frac` katından parlaksa doku; dışında kardiyomiyosit nesnesi oluşmaz, eşikler yalnız dokulu ve kapıdan geçen karolardan kalibre edilir (`tissue_mask` ayarı) | numpy, scipy | `plugins/wga_ib4/plugin.py` |
| `plugins/wga_ib4/segment.py` + `fusion.py` | IB4 kapiller: dışbükey zarf iç dairesi çapı 14 µm'yi aşan bileşen büyük damardır, atılır (Q-VAT, `capillaries.max_equivalent_diameter_um`); kapiller:CM oranı paydası şekil filtreli profiller (`in_ratio`), payı kenarı 2 µm içindeki profillere eşit paylaştırılan kapillerlerin oran hücrelerine düşen kısmı (`capillaries_on_ratio_cm`, `fusion.capillary_cm_contact_um`) | numpy, scipy, scikit-image | `plugins/wga_ib4/plugin.py` |
| `qc/` | kalibre ölçek çubuklu QC görselleri, küçük resimler, canlı ilerleme | pillow | `core/engine` |
| `aggregate/` | kesit -> hayvan (`animal.py`), çok organlı master tablo, Prism CSV, korelasyonlar (`master.py`, `export.py`) | pandas, pyarrow | `plugins/` çıktıları |
| `hitl/` | kırpık dışa aktarma, hayvan bazlı train/val bölme, Cellpose eğitimi/eval, model kayıt defteri (`models/<stain>/<organ>/vNNN/`; `best.json` = eval kapısından geçen son sürüm, `latest` = en yüksek sürüm, `default` = best yoksa latest), Napari widget'ları | cellpose, torch, napari | `plugins/`, `models/` |
| `ui/` | Streamlit sayfası (`app.py`) + başsız UI mantığı (`core.py`, koddan çıkarıldı: README'ye göre) | streamlit | CLI komutları |
| `fixtures/` | doğruluk referanslı sentetik kesitler (testler ve demo) | numpy | `tests/` |
| `agent/` | ajan (Claude Code) sözleşmesi: `--json` zarfı, sabit çıkış kodları, izin listeli ajan görünümü (`view.py` `VIEWS`, gizlilik tek noktada), `--json` kipinde stderr'in `01_analysis/agent.log`'a yönlendirilmesi, `status` durum okuyucu, `explain` (koşunun ayarı ve modeli); belge `docs/agent-cli.md`; ajan skill'i `.claude/skills/histoai/` (SKILL.md + yalnız ekleme `learnings.md`) | typer | `cli.py`, koşu klasörleri |
| `proposals/` | ajanın ayar önerileri: `.histoai/proposals/<id>.json`; yalnız UI (`decide`) onaylar/reddeder ve kararı proje dışındaki anahtarla imzalar (`approval.py`), CLI onaylayamaz. Onaylı öneri `proposal-run` ile aday koşar ve kapıya girer (`candidate.py`); geçen fark imzalı proje varsayılanı olur (`.histoai/defaults.json`, `defaults.py`, kapı kaydıyla). `analyze` proje varsayılanını eklenti varsayılanı ile `--params` arasına koyar; öneri dosyalarını okumaz | pydantic, hmac | `cli.py` (propose, proposals, proposal-run, analyze), `ui/app.py` |
| `eval/` | programın kesit tablosunu araştırmacının elle ölçümüyle karşılaştırır; görüntü görmez, yalnız tablo alır: `metrics.py` (`agreement`: ölçüm başına Bland-Altman sapma ve uyum aralığı, Lin CCC, yüzde hata, n), `tables.py` (elle ölçüm okuma, `columns.yaml` sütun eşleme, program sütunları `PROGRAM_COLUMNS`, eşleştirme), `project.py` (`05_manual/` şablonu ve tam tablolar; ajana yalnız toplamlar), `split.py` (dondurulmuş hayvan ayrımı `05_manual/split.json`), `gate.py` (kapı: test hayvanları üzerinde eşli bootstrap-t, tekrar farkı çıtası, eski onaylı setler `05_manual/gate_sets.json`) | pandas, numpy | `cli.py` (eval), `agent/view.py` |
| `cli.py` | `histoai` komutları: inspect, sheet, analyze, aggregate, convert, fixtures, hitl, ui, plugins, device, status | typer | hepsi |
| `cli_eval.py`, `cli_common.py` | `histoai eval ...` alt uygulaması (cli.py 800 satırı aşmasın diye ayrıldı) ve ortak `JsonOpt` / `agent_errors` | typer | `cli.py` |

## Data
- Girdi: `.lif` dosyaları ve örnek tablosu (CSV); disk üzerinde yerinde okunur. Çıktı klasörü `HISTOAI_OUTPUT_DIR` ile (harici diske) yönlendirilebilir.
- Çıktı: koşu başına `sections.*`, `animals.*`, hücre/vessel tabloları, QC PNG'leri, `*_run_<UTC>.json` koşu kaydı; `aggregate` ile `animal_master.*`, `prism/*.csv`, `correlations.*`.
- Modeller: `models/<stain>/<organ>/vNNN/` (ağırlık + `model.json`, sürümler ezilmez). `HISTOAI_MODELS_DIR`.
- Kullanıcı hafızası: `roi_memory.json` (ROI kapısı onay/ret) (koddan çıkarıldı: konumu `roi_gate.py` içindeki proje klasörü kuralına bağlı).
- Görüntü ve veri dosyaları git dışındadır (`test_*-FLR/`, `runs/`, `_runs/` ignore).

## Runtime and deploy
Arkadaşın Mac'inde yerel venv (`pip install -e ".[lif,dev,ml,gui,ui]"`). Dağıtım yok; değişiklik repodan çekilerek ulaşır (koddan çıkarıldı). Geri alma: git. Bu kopya Windows'ta `~/dev/histoai` (çalışma kopyası), özel GitHub reposu kolsagg/histoai.

## Build vs buy
- Hazır: bioio/readlif (okuma), Cellpose (isteğe bağlı segmentasyon), Napari (inceleme), Streamlit (arayüz).
- Kendi yazılan: karolama motoru, boya eklentileri, birleştirme, HITL akışı, Prism/korelasyon çıktıları.

## Deferred / planned
- P1: eval sistemi, programın çıktısı ile elle ölçümün karşılaştırılması ve kapı.
- P2: inceleme raporundaki hata düzeltmeleri (reports/2026-12-11-histoai-inceleme.md).
- P3: Qwen kapısının yerine kullanıcı tıklamalarından eğitilen küçük yerel sınıflandırıcı (O1).
- P4: ajan CLI: `--json` zarfı, çıkış kodları ve `status` hazır (`agent/`); explain, propose, eval komutları planlı.
- P5: arayüz sayfaları, arkadaşın gözden geçirmesi için.
- P6: küçük skill ve learnings.md.
