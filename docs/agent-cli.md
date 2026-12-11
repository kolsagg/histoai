# Ajan CLI sözleşmesi (`--json`)

Ajan (Claude Code) histoai'yi `--json` bayrağıyla çalıştırır. Kod: `src/histoai/agent/`. Ajana anlatan skill: `.claude/skills/histoai/SKILL.md` (komut listesi bu belgeyle uyumlu olmalı, `tests/test_skill_commands.py`).

## Zarf

`--json` verildiğinde stdout'a yalnız tek satırlık bir JSON zarfı yazılır; stderr boş kalır.

```json
{"ok": true, "command": "status", "run_id": null, "summary": {"runs": [...]}, "error": null}
```

- `ok`: komut başarılı mı.
- `command`: çalışan komut.
- `run_id`: komut bir koşu ürettiyse kimliği (`analyze_run_<UTC>`), yoksa `null`.
- `summary`: komutun özeti; yalnız izin listesindeki alanlar (aşağıda). Hata varsa `null`.
- `error`: `{code, message, suggestion}` ya da `null`. Metinler sabittir (`ERRORS`); istisna metni ve dosya yolu ajana gitmez, beklenmeyen hatada yalnız istisna türü gider.

Hatalı bayrak ya da bilinmeyen komut gibi argüman hataları da zarf olur: `bad_args`, çıkış kodu 2, sabit metin (Click'in argüman değerini yineleyen mesajı gösterilmez).

## Günlükler (karar B1)

Ajan komutları kabukta çalıştırdığı için stderr'i de okur. Bu yüzden `--json` kipinde günlükler, Python uyarıları ve stderr'e yazılan her şey komutun hedeflediği projenin `01_analysis/agent.log` dosyasına eklenir (proje izin dosyası bu klasörü ajana kapatır). Hedef proje komutun `PATH` / `--path` değeri, `analyze`da numune listesinin klasörüdür; çalışma klasörüne bakılmaz (ajan her yerde `01_analysis` açıp günlüğü okuyamasın). Proje bilinmiyorsa ya da altında `01_analysis` yoksa günlük atılır. Zarf günlüğün içeriğini taşımaz; beklenmeyen hatanın önerisi yalnız bu sabit yolu anar. Sınır: C kütüphanelerinin doğrudan işletim sistemi düzeyinde stderr'e yazdığı satırlar yakalanmaz.

## Çıkış kodları

Sabittir, sürümler arasında değişmez (`tests/test_agent_cli.py::test_exit_codes_are_fixed`).

| Kod | Ad | Anlam |
|---|---|---|
| 0 | `OK` | başarılı |
| 1 | `UNEXPECTED` | beklenmeyen hata |
| 2 | `BAD_ARGS` | hatalı argüman |
| 3 | `NOT_FOUND` | bulunamadı |
| 4 | `GATE_FAILED` | eval kapısında kaldı |
| 5 | `AWAITING_APPROVAL` | araştırmacı onayı bekliyor |

## Gizlilik: ajan görünümü

`summary` içindeki her alan `src/histoai/agent/view.py` içindeki `VIEWS` izin listesinden geçer. Listede olmayan alan yazılmaz; doğrulayıcıya uymayan değer (yanlış tür, kalıba uymayan dize) düşürülür. Ajana hiçbir zaman gitmeyenler: kesit ya da hayvan bazında değer, elle ölçüm değeri, grup etiketi, numune ve dosya adı, görüntü yolu.

Bir kesitten söz etmek gerekirse gerçek ad yerine anonim kod kullanılır: `kesit-NN`; kod evreni projenin numune listesidir (sıralı benzersiz hayvan/kesit çiftleri, 1 tabanlı sıra; yalnız program tablosunda olan çiftler sona eklenir; `src/histoai/eval/codes.py`), koşuya göre değişmez. Kodun gerçek adla eşleşmesi yalnız yerelde (UI) görülür.

Fark saldırısına karşı (`eval compare` / `eval points`): toplam sayılar yalnız bütün uygun elle ölçülmüş kesitler **tek bir koşuda** (01_analysis altındaki en son koşu) gerçek ölçümle eşleşince ve bu kesitler en az `min_animals` (6) hayvana yayılınca verilir; değilse `status` `veri yetmiyor`, çıkış 4, yalnız sayımlar. Böylece ajan bir kesiti düşürüp iki toplamın farkından tek kesit değeri çıkaramaz. Eval yalnız `01_analysis/` altındaki koşuları ve `05_manual/` içindeki elle ölçüm dosyalarını okur; izin dosyası ajanın bu iki klasöre yazmasını kapatır. Hayvan bazında baskınlık denetimi yok.

**Kalan risk.** İzin dosyası yalnız ajanın dosya araçlarını (Read/Edit) kapatır. Kabuk erişimi olan bir ajan hazırladığı bir numune tablosuyla ya da hayvan alt kümesiyle `histoai analyze` koşturup iki tam koşunun toplamlarının farkından tek hayvan ya da kesit değerini yine çıkarabilir. Kabuk komutlarıyla sahte bir proje klasörü kurup gerçek elle ölçüm ve program dosyalarını içine kopyalayarak eval'i ona da yöneltebilir. Bunları ancak ajanı ayrı bir OS kullanıcısında ya da kum havuzunda (sandbox) çalıştırmak tam olarak engeller. İzin dosyasının (`<proje>/.claude/settings.json`) proje kuralları proje köküne bağlı `/yol` kalıplarıdır: Claude Code proje kök klasöründe başlatılmazsa bu kurallar etkin değildir, ajan proje kökünü çalışma klasörü yaparak başlatılmalıdır. Uzantı kuralları hem küçük hem büyük harfli yazımıyla ayrı ayrı yazılır (`.tif` ve `.TIF`, `.zarr` ve `.ZARR`); karışık harfli yazım (`.Tif`) kapsanmaz.

## Yeni bir `--json` komutu eklemek

1. `VIEWS`'a komutun özet şeklini ekle (yalnız gereken alanlar, dizeler kalıpla).
2. Gerekirse `ERRORS`'a sabit metinli hata kodu ekle.
3. Komutta `if json_out: run_json("<komut>", lambda: ...)`.
4. Testte çıktıyı `tests/agent_privacy.py::assert_agent_safe(res.stdout, ..., stderr=res.stderr)` ile denetle.

## Komutlar

### `histoai status [YOL] --json`

`YOL`: proje klasörü ya da `histoai analyze --out` klasörü (varsayılan: bulunulan klasör); kendisi ve iki alt düzeyi taranır. Koşu yoksa `not_found` (3).

`summary.runs[]` (en yenisi önce): `run_id`, `state` (`running` / `done` / `failed` / `unknown`), `stain`, `sections_done`, `sections_total`, `sections_failed` (yalnız `done` iken; koşu kaydındaki hatalı kesit sayısı, adları ve hata metinleri gitmez), `duration_s`, `failed_section` (yalnız `failed` iken, `kesit-NN`). `unknown`: canlı önizleme kapalıyken kayıt yok (koşu sürüyor ya da yarıda kesildi).

### `histoai analyze NUMUNE_LISTESI [...] --json`

Normal koşuyu yapar; ekran çıktısı (kesit başına değerler, yollar) atılır, günlükler `01_analysis/agent.log`'a gider. `summary`: `n_sections_ok`, `n_sections_failed`; `run_id` zarfın üst alanındadır. `--stain all` iken sayılar bütün boyaların toplamı, `run_id` en yeni koşununkidir. Hatalı argüman ya da koşu ayarı hatası `bad_args` (2). `aggregate`, `export-results`, `inspect`, `hitl` `--json` almaz.

### `histoai eval template [YOL] --json`

Proje klasöründe (varsayılan: bulunulan klasör) `05_manual/` oluşturur ve içine boş elle ölçüm tablosu `manual_measurements.csv` (`hayvan, kesit, ölçüm, değer, tekrar`; UTF-8 BOM, Excel uyumlu) ile sütun eşleme dosyası `columns.yaml` yazar. Var olan dosyanın üstüne yazmaz.

`summary`: `columns` (şablon sütunları), `measurements` (ölçüm adları: `csa`, `capillary_density`, `capillary_to_cm_ratio`, `interstitial_fibrosis`, `adipocyte_area`), `files_written` (0, 1 ya da 2).

**Eşleme dosyası** (Q13: araştırmacının gerçek başlıkları henüz bilinmiyor). `columns`: histoai sütun adı -> araştırmacının başlığı; `measurements`: araştırmacının ölçüm adı -> histoai ölçüm adı. Eksik anahtar varsayılan adı kullanır. Ayırıcı (`,` / `;`) kendiliğinden tanınır, ondalık virgül kabul edilir; boş değerli satır atlanır, tekrar ölçümler kesit başına ortalanır. Yalnız uzun biçim okunur.

```yaml
columns: {hayvan: Mouse, kesit: Slide, ölçüm: Parameter, değer: Value}
measurements: {"CSA (um2)": csa, "Cap density": capillary_density}
```

### `histoai eval compare [YOL] [--manual CSV] [--map YAML] --json`

Programın kesit tablosunu (`YOL/01_analysis` ve iki alt düzeyindeki `sections.csv`; yalnız en son tek koşu, koşular karıştırılmaz) elle ölçümle `(hayvan, kesit, ölçüm)` üzerinden eşleştirir. Varsayılanlar: `05_manual/manual_measurements.csv`, `05_manual/columns.yaml` (yoksa belgelenen başlıklar). Fark yönü `program - elle`.

Ölçüm başına hesap (`src/histoai/eval/metrics.py`): sapma ve %95 uyum aralığı (Bland-Altman, sapma -+ 1.96 SD), Lin CCC, Pearson r, yüzde hata (ortalama |fark| / |elle|; elle değeri 0 olan kesit atlanır), n. Bu tam sonuç ve kesit bazında eşleşmiş tablo yalnız yerele yazılır: `05_manual/compare_metrics.csv`, `05_manual/compare_sections.csv`.

Ayrım (`05_manual/split.json`) varsa yalnız ayarlama hayvanları kullanılır, test hayvanları dışarıda kalır (`scope` `tune`); yoksa bütün hayvanlar (`scope` `all`). Yerel tablolar da aynı kapsamdadır.

`summary`: `status` (`ok` / `veri yetmiyor`), `scope`, `min_animals`, `manual_rows_unused` (eşleşmeyen ya da eşlenmemiş ölçüm adlı elle ölçüm satırı sayısı), `measurements[]`: `measurement`, `n_sections`, `n_animals`, ve sayılar verilebiliyorsa `percent_error`, `ccc` (tek kesitte `null`), `direction` (`over` / `under` / `none`, program fazla mı az mı ölçüyor); verilemiyorsa yerine `n_sections_eligible` (kapsamdaki elle ölçülmüş kesit sayısı). Bir ölçümde sayılar ancak kapsamdaki bütün elle ölçülmüş kesitler en son koşuda eşleşir ve en az 6 hayvana yayılırsa verilir; herhangi bir ölçümde verilemiyorsa `status` `veri yetmiyor`, çıkış 4. Sapma ve uyum aralığı ölçüm biriminde olduğu için ajana gitmez.

`--manual` / `--map` yalnız `05_manual/` içinden okunur; dışarıdaysa `manual_outside_project` (2).

Hatalar: `01_analysis` altında koşu yoksa `not_found` (3), elle ölçüm tablosu ya da verilen eşleme dosyası yoksa `manual_not_found` (3), sütun eksik / eşleme okunamıyor / sayı olmayan değer `manual_bad_format` (2), hiçbir satır eşleşmiyorsa `eval_no_match` (3).

### `histoai propose --set KEY=VALUE ... --rationale METIN [--expected METIN] [--stain wga_ib4] [--path PROJE] --json`

Ayar önerisi yazar: `<proje>/.histoai/proposals/<id>.json` (id, created, stain, diff `{anahtar: {old, new}}`, rationale, expected_effect, status `bekliyor`, decision). Ayarlara dokunmaz. `KEY` boyanın parametre modelindeki noktalı anahtardır (`segmentation.threshold_scale`), `VALUE` JSON. Bilinmeyen boya/anahtar, geçersiz değer, boş fark ya da 1000 karakterden uzun metin: `invalid_proposal` (2). Başarıda çıkış kodu **5** (onay bekliyor), `ok: true`. `summary`: `proposal_id`, `status`, `changed_keys` (değerler gitmez).

### `histoai proposals [PROJE] --json`

`summary.proposals[]`: `proposal_id`, `status` (`bekliyor` / `onaylandı` / `reddedildi` / `kapıdan geçti` / `kapıda kaldı`), `stain`, `changed_keys`, `n_changes`; `summary.counts`: durum başına sayı. Gerekçe ve ayar değerleri gitmez. Proje klasörü yoksa `project_not_found` (3).

CLI'da onay komutu ve gizli bayrak yoktur; `onaylandı`/`reddedildi` durumunu yalnız UI sayfası (`ui/app.py` "Agent proposals", `proposals.decide`) verir ve kararı koşu kimliği ile o andaki ayar görüntüsüyle kaydeder ve proje dışındaki anahtarla (`~/.histoai/approval.key`, `HISTOAI_APPROVAL_KEY` ile değişir) imzalar. Analiz öneri dosyalarını okumaz; yalnız kapıdan geçmiş ayarları (`.histoai/defaults.json`) okur. Öneri farkındaki `old` projedeki şu anki varsayılandır (eklenti varsayılanı + proje varsayılanı).

### `histoai roi-accuracy [PROJE] --json`

ROI sınıflandırıcısının doğruluğunu hayvan bazında çapraz doğrulamayla (aynı hayvan hiçbir katmanda hem eğitim hem testte değil) `02_hitl_crops/roi_memory.json` etiketlerinden hesaplar. `summary`: `method` (`classifier` / `not enough labels`), `accuracy` (katmanlar üzerinden havuzlanmış; yetersiz etikette `null`), `n_labels`, `n_animals`, `n_folds`. Etiket sayısı `MIN_LABELS` altındaysa, 2'den az hayvan ya da tek sınıf varsa hata değil `not enough labels` özeti döner (çıkış kodu 0). Katman, hayvan ya da karo bazında değer ve hayvan adı gitmez; yalnız UI ("ROI classifier accuracy") katman doğruluklarını yerelde gösterir. Hayvan, hafıza kaydının `section_id` alanından (`<hayvan>/<kesit>`) alınır; bu biçimde olmayan kayıtlar (`manual`, boş) dışarıda kalır. Proje klasörü yoksa `project_not_found` (3).

### `histoai eval split [PROJE] [--manual CSV] [--map YAML] --json`

Elle ölçülmüş hayvanları (elle ölçüm tablosundaki `hayvan` değerleri) bir kez ayarlama (`tune`) ve test kümelerine ayırır ve `05_manual/split.json`e yazar (hayvan kimlikleri içerir; izin dosyası klasörü ajana kapatır). Ayrım hayvan bazındadır: bir hayvanın bütün kesitleri aynı kümededir.

- İlk çağrı: sabit tohumlu (`SEED`) karıştırma, test payı `TEST_FRACTION` = 0.5 (yukarı yuvarlanır).
- Sonraki çağrılar var olan hiçbir atamayı değiştirmez. Elle ölçüm tablosuna sonradan eklenen hayvan, `sha256(tohum:hayvan)` değerine göre aynı payla kümelere eklenir (ekleme sırasına bağlı değil). Yeni hayvan yoksa dosyaya dokunulmaz.
- Sıfırlama komutu yoktur; ayrımı baştan kurmak için araştırmacı dosyayı elle siler.

`summary`: `state` (`created` / `unchanged` / `extended`), `n_tune`, `n_test`, `n_added`, `test_fraction`, `seed`. Hayvan kimliği gitmez. Hatalar: elle ölçüm tablosu yoksa `manual_not_found` (3), okunamıyorsa `manual_bad_format` (2), ilk ayrımda 2'den az hayvan `split_too_few_animals` (3).

### `histoai eval gate [PROJE] --candidate KLASÖR --current KLASÖR [--manual CSV] [--map YAML] --json`

Aday (`--candidate`) ile mevcut (`--current`) analiz klasörlerinin kesit tablolarını (`sections.csv`, iki alt düzeye kadar; aynı kesitte en son koşu) aynı elle ölçüm tablosuyla karşılaştırır. Yalnız **test kümesindeki hayvanlar** ve üç tarafta da bulunan kesitler kullanılır; ayarlama kümesi kapıya girmez. Kod: `src/histoai/eval/gate.py`.

Hesap:

- Kesit hatası: `|program - elle| / |elle| * 100` (tekrar ölçümleri kesit başına ortalanır; elle değeri 0 olan kesit atlanır).
- Tekrar ölçümü varsa (aynı hayvan, kesit, ölçüm için birden çok satır) çıta `threshold` = araştırmacının tekrar farkı: tekrarlı kesitlerde `(en büyük - en küçük) / ortalama * 100`, ölçüm başına ortalama (bütün elle ölçülmüş hayvanlardan). Kesit hatası `max(0, hata - threshold)` olur: araştırmacının kendi tekrar farkı içindeki hata ne iyileşme ne kötüleşme sayılır. Tekrar yoksa `threshold` `null`, çıta 0.
- Hayvan başına ortalama kesit hatası; fark `d = aday - mevcut` (negatif = aday daha iyi).
- Eşli bootstrap: hayvanlar yerine koyarak `n_bootstrap` = 10000 kez yeniden seçilir (sabit tohum, aynı girdi aynı sonucu verir); ortalama d için studentize (bootstrap-t) güven aralığı `[ci_low, ci_high]`. Düz yüzdelik aralık seçilmedi: 6 hayvanlık benzetimde sıfır etkide "iyileşme" kararını hedefin yaklaşık 5 katı sıklıkta veriyordu.
- Aralık düzeyi `ci_level` = 1 - 0.05 / k (Bonferroni; k = yeterli hayvanı olan ölçüm sayısı): birden çok ölçümden birinin şans eseri iyileşmesi kapıyı geçirmesin.
- Asgari hayvan `min_animals` = 6 test hayvanı (ölçüm başına).

Ölçüm başına `change`: `better` (`ci_high < 0`), `worse` (`ci_low > 0`), `no_change` (aralık sıfırı kapsıyor), `too_few_animals`.

Karar (`decision`) ve gerekçe (`reasons`):

| Karar | Ne zaman | `reasons` | Çıkış kodu |
|---|---|---|---|
| `kaldı` | bir ölçümde `worse`; kayıtlı bir eski sette `worse`; adayda mevcut sonucun test kesitlerinden biri eksik | `worse_measurement`, `worse_old_set`, `missing_sections` | 4 |
| `veri yetmiyor` | kötüleşme yok ama bir ölçümde test hayvanı 6'dan az, ya da hiçbir ölçüm `better` değil | `too_few_animals` / `ci_covers_zero` | 4 |
| `geçti` | en az bir ölçüm `better`, hiçbiri `worse`, hepsinde yeterli hayvan, hiçbir eski sette kötüleşme yok | `improved` | 0 |

Çıkış kodu yalnız `geçti`te 0'dır: `veri yetmiyor` da değişikliği kalıcı yapmaz, belirsiz sonuç başarı sanılmasın diye 4 verir; hangisi olduğu `summary.decision`dadır.

**Eski onaylı setler.** `geçti` kararında o kapının test kesitleri `05_manual/gate_sets.json`e set olarak eklenir (aynı set ikinci kez eklenmez). Sonraki her kapıda aday her setle ayrıca karşılaştırılır; bir sette herhangi bir ölçüm `worse` ise karar `kaldı` (`worse_old_set`). Setin bir ölçümünde 6'dan az hayvan varsa o ölçüm o sette denetlenemez. `old_sets`: `n_sets`, `n_checked` (en az bir ölçümü denetlenen set), `n_worse`.

**Kaç ölçüm daha.** Ölçüm başına `more_test_animals`: az hayvanda `6 - n`; aralık sıfırı kapsıyor ve aday ortalamada iyiyse, aralık yarı genişliğinin `1/sqrt(n)` ile daraldığı varsayımıyla `n * (yarı genişlik / |ortalama fark|)^2 - n` (kaba yaklaşım); aday ortalamada iyi değilse `null` (daha çok veri iyileşme göstermez). Üst düzeyde `veri yetmiyor` iken `more_animals` = gereken ek test hayvanı / `test_fraction` (yeni hayvanların yarısı ayarlama kümesine düşer: elle ölçülecek yeni hayvan sayısı), `more_sections` = `more_animals` x test hayvanı başına ortalama kesit. Yeni hayvanlar ölçüldükten sonra `histoai eval split` onları kümelere ekler.

Serbest `eval gate` (`--json` ve düz metin) test hayvanlarındaki hata ve güven aralığını ajana vermez: test kümesi ayar aramasında kullanılmasın. `--candidate` / `--current` `01_analysis/` altında olmalı, değilse `run_outside_analysis` (2). Serbest kapı `geçti` dese de `gate_sets.json`e set eklemez; ekleyen yalnız onaylı öneri yolu (`proposal-run`). Tam sonuç (hatalar, aralıklar) yerelde `05_manual/gate_result.json`a yazılır ve UI'da görülür.

`summary` (ajana yalnız bunlar gider): `decision`, `reasons`, `measurements[]` (`measurement`, `n_animals`, `n_sections`), `n_test_animals`, `n_unassigned_animals` (elle ölçülmüş ama ayrıma eklenmemiş hayvan: `eval split` çalıştırılmalı), `n_sections_missing`, `old_sets`, `more_animals`, `more_sections`, `ci_level`, `n_bootstrap`, `min_animals`. Hayvan ya da kesit kimliği ve hayvan/kesit bazında değer gitmez.

Hatalar: ayrım yoksa `split_not_found` (3), aday ya da mevcut klasörde koşu yoksa `not_found` (3), elle ölçüm hataları `eval compare` ile aynı, hiçbir test kesiti eşleşmiyorsa `eval_no_match` (3).

### `histoai proposal-run ID [--path PROJE] --json`

UI'da onaylanmış öneriyi aday olarak koşturur ve eval kapısına sokar. Ajan çalıştırabilir; onay veremez.

1. Öneri `onaylandı` olmalı ve daha önce kapıya girmemiş olmalı; değilse `proposal_not_approved` (5). Onay imzası tutmazsa (dosya elle değişmiş, sahte onay) `approval_invalid` (5); hiçbir koşu başlamaz.
2. Dondurulmuş test hayvanlarında (`05_manual/split.json` `test`; yoksa `split_not_found` (3)) iki `histoai analyze`: mevcut (proje varsayılanları) ve aday (varsayılan + öneri farkı), `.histoai/candidates/<id>/{current,candidate}` altına. Ekran çıktısı aynı klasörde `current.log` / `candidate.log`; izin dosyası klasörü ajana kapatır. Koşu başarısızsa `candidate_run_failed` (1).
3. `eval gate` kuralı. `geçti`: fark proje varsayılanı olur (`.histoai/defaults.json` `stains`), öneri `kapıdan geçti`, çıkış 0; test kesitleri eski onaylı setlere eklenir. `kaldı`: varsayılan aynen kalır, öneri `kapıda kaldı`, çıkış 4; yeniden koşturulmaz, yeni öneri yazılır. `veri yetmiyor`: varsayılan aynen kalır, öneri `onaylandı` kalır (son sonuç önerinin `last_gate` alanında: `decision`, `at`, `reasons`), çıkış 4; araştırmacı hayvan ekleyince aynı öneri yeniden koşturulabilir.

Fark kayıtlı bir modeli (`segmentation.cellpose_model` = `boya/organ/latest` gibi) gösteriyorsa ref koşudan önce sabit sürüme (`boya/organ/vNNN`) çevrilir; aday o sürümle koşar ve `geçti`te kayıttaki `best` yalnız o sürüme ilerler. Çözülemeyen ref `invalid_proposal` (2).

Her karar (geçse de kalsa da) `.histoai/defaults.json` `log` kaydına yazılır: `proposal_id`, `stain`, `at`, `decision`, `applied`, `changes` (`old`/`new`), `approved_by`, `approved_at`, `reasons`, `measurements`, `n_test_animals`. Dosya imzalıdır: elle değişirse `histoai analyze` ve `proposal-run` `defaults_invalid` (2) ile durur; dosyayı silmek eklenti varsayılanlarına döner.

`summary`: `proposal_id`, `status`, `decision`, `reasons`, `measurements[]` (`eval gate` ile aynı alanlar), `n_test_animals`. Ayar değerleri, hayvan/kesit kimliği ve kesit bazında değer gitmez. Bilinmeyen kimlik `proposal_not_found` (3).

`HISTOAI_APPROVAL_KEY` anahtarı başka klasöre taşırsa izin dosyası o klasörü de kapatır (proje açıldığı anda tanımlı olmalı). Neyi engellemez: imza anahtarı ve `.histoai/` aynı kullanıcının dosyalarıdır. İzin dosyası ajanın Read/Edit araçlarını kapatır; kabuk ya da Python çalıştıran bir ajan anahtarı okuyup onay uydurabilir, dosyaları silebilir. Bunu ancak ajanı ayrı bir OS kullanıcısında ya da kum havuzunda (sandbox) çalıştırmak engeller.
## `histoai explain RUN [PATH] --json`

Bir koşunun hangi ayarlarla ve hangi modelle yapıldığını söyler; veri yok. `RUN` `histoai status`un verdiği koşu kimliğidir (`analyze_run_<UTC>`); `PATH` proje ya da `analyze --out` klasörü. Kimlik biçime uymuyorsa ya da kayıt yoksa `not_found` (3).

`summary`: `run_id`, `stain`, `n_sections`, `backend`, `model` (`kind`: `builtin` / `registry` / `file`; `name`: yerleşik ad ya da `boya/organ/vNNN`, `file` iken ad yok), `settings[]` (`key`, sayısal `value`), `flags[]` (`key`, `true`/`false`), `n_other_settings` (metin ve liste ayarlar: yol ya da ad olabilir, yalnız sayılır).

## Model kaydında `best`

Kayıt kökü: `--models-dir`, yoksa `HISTOAI_MODELS_DIR`, yoksa projenin `03_models/` klasörü (numune listesi proje kökündeki `sample_sheet.csv` ise ve `proposal-run`da; UI proje açınca ortam değişkenini buna ayarlar). Çalışma klasörüne göre `./models` yalnız projesiz koşularda kullanılır. `<kayıt>/<boya>/<organ>/best.json` eval kapısından geçen son sürümü tutar. `latest` hep en yüksek sürümdür; kapıda kalan yeni model `latest`i ilerletir, `best`i değil. `ModelRegistry.advance_best(ref, decision)` yalnız `decision == "geçti"` iken ve yalnız sabit sürüme (`vNNN`; `latest`/`best`/`default` `ValueError`) ilerletir. Onu çağıran tek yol onaylı önerinin kapıdan geçmesidir (`proposal-run`). `<boya>/<organ>/best` kayıtlı `best`e, `<boya>/<organ>/default` `best`e çözülür; hiç geçen model yoksa `latest`e düşmez: kayıt çözümü `KeyError` verir, hücre bölütleme ise yerleşik `cyto3`e döner. Cellpose arka ucu seçili ve `segmentation.cellpose_model` verilmemişse analiz kayıttaki `best` sürümü (sabit `vNNN` olarak koşu kaydına yazılır, `explain` bunu gösterir) ya da yoksa `cyto3`ü kullanır; açık değer her zaman önceliklidir.

`best.json` onay anahtarıyla imzalanır (`proposals/approval.py`; imza boya/organ/sürümü ve ağırlık özetini kapsar). İmzası olmayan ya da tutmayan `best.json` yok sayılır (günlüğe uyarı düşer): `best` yoktur, analiz `cyto3`e döner. Eski sürümlerin yazdığı imzasız `best.json` da böyledir: o model kapıdan yeniden geçene (`proposal-run`) kadar varsayılan olmaz. İzin dosyası `03_models/`u ajanın Read ve Edit araçlarına kapatır: `model.json` veri seti yolunu ve eğitim/doğrulama hayvan kimliklerini tutar.

### `histoai eval points [PROJE] [--tolerance-um 3.0] --json`

Kapiller nokta işaretleme eval'i (görüntü okumaz). Araştırmacı damarları `05_manual/capillary_points.csv`ye yazar: sütunlar `hayvan, kesit, x_um, y_um`, her satır bir damar, koordinat µm ve kesit koordinatında (programın `capillaries.csv` içindeki `centroid_x_um/centroid_y_um` ile aynı eksen). Program noktaları `01_analysis/` altındaki en son tek koşunun `<hayvan>/<kesit klasörü>/capillaries.csv` dosyasındaki `counted` satırlarıdır; koşular karıştırılmaz. Kesit ancak `sections.csv` satırında kapiller ölçümü (`capillary_density_per_mm2`) varsa koşuda sayılır; yer tutucu satır eksik sayılır. Kod: `src/histoai/eval/points.py`.

- Eşleme bire birdir: mesafesi `tolerance_um` (varsayılan 3 µm, kapiller çapı ~5 µm) içindeki çiftler arasında Hungarian (`scipy.optimize.linear_sum_assignment`; önce en çok eşleşme, sonra en küçük toplam mesafe).
- TP = eşleşen, FP = eşleşmeyen program noktası, FN = eşleşmeyen işaret. `f1 = 2TP / (2TP + FP + FN)` (bütün kesitlerin toplamından, mikro). `count_error_percent` = kesit başına `|program - elle| / elle * 100` ortalaması; `direction` toplamda program fazla (`over`) ya da eksik (`under`) sayıyor.
- Ayrım varsa yalnız ayarlama hayvanları (`scope` `tune`), yoksa hepsi (`all`). Kesit bazında tam tablo `05_manual/points_sections.csv`ye yazılır.
- Sayılar ancak nokta tablosundaki her kesit koşuda varsa (`n_sections_missing` 0) ve en az 6 hayvan varsa verilir; değilse `status` `veri yetmiyor`, çıkış 4, yalnız sayımlar.

`summary`: `status`, `scope`, `min_animals`, `n_sections`, `n_animals`, `n_sections_missing`, `tolerance_um`, ve sayılar verilebiliyorsa `tp`, `fp`, `fn`, `f1`, `count_error_percent`, `direction`. Hatalar: nokta tablosu yoksa `points_not_found` (3), okunamıyorsa `points_bad_format` (2), hiçbir kesit eşleşmezse `eval_no_match` (3).

### `histoai eval suggest [PROJE] [--n 10] --json`

Elle ölçülmesi en faydalı kesitler: `n` kesitin yaklaşık %70'i hatalı görünen, %30'u rastgele. Kod: `src/histoai/eval/suggest.py`, kodlar `src/histoai/eval/codes.py`.

- "Hatalı görünen" elle veri gerektirmez: koşuda hata veren ya da ölçümü boş kalan kesit en üstte, sonra kesitin koşu dağılımına göre en uç ölçümü (sağlam z: `|x - medyan| / (1.4826 MAD)`). Rastgele pay kalan kesitlerden sabit tohumla (`seed`) seçilir: aynı girdi aynı listeyi verir.
- Elle ölçülmüş kesitler çıkarılır. Ayrım (`split.json`) varsa yalnız ayarlama hayvanlarının kesitleri önerilir (`scope: tune`); "hatalı görünen" seçmek önyargılıdır, test hayvanı seçilirse kapı kararı şişer. Ayrıma henüz eklenmemiş ve ayrımın özetiyle test'e düşecek hayvan da çıkarılır. Ayrım yoksa `scope: all`.
- Kod `kesit-NN`: projenin numune listesindeki sıralı benzersiz (hayvan, kesit) çiftlerinde 1 tabanlı sıra (`code_table`; program tablosuna özgü çiftler sona eklenir). Gerçek adlı tam liste `05_manual/suggested_sections.csv`de (`code, reason, animal_id, section_id, score`); UI'da "Sections worth measuring by hand" bölümünde görünür.

`summary`: `sections[]` (`code`, `reason`: `looks_wrong` / `random`), `n_suggested`, `n_looks_wrong`, `n_random`, `n_candidates`, `n_already_measured`, `scope`, `seed`. Hata: koşu yoksa `not_found` (3).
