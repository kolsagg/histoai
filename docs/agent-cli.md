# Ajan CLI sözleşmesi (`--json`)

Ajan (Claude Code) histoai'yi `--json` bayrağıyla çalıştırır. Kod: `src/histoai/agent/`.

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

Ajan komutları kabukta çalıştırdığı için stderr'i de okur. Bu yüzden `--json` kipinde günlükler, Python uyarıları ve stderr'e yazılan her şey çalışma klasöründeki `01_analysis/agent.log` dosyasına eklenir (proje izin dosyası bu klasörü ajana kapatır). Çalışma klasöründe `01_analysis` yoksa atılır. Zarf günlüğün içeriğini taşımaz; beklenmeyen hatanın önerisi yalnız bu sabit yolu anar. Sınır: C kütüphanelerinin doğrudan işletim sistemi düzeyinde stderr'e yazdığı satırlar yakalanmaz.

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

Bir kesitten söz etmek gerekirse gerçek ad yerine anonim kod kullanılır: `kesit-NN`, kesitin o koşudaki 1 tabanlı sırası (`section_code`). Kodun gerçek adla eşleşmesi yalnız yerelde (UI) görülür.

## Yeni bir `--json` komutu eklemek

1. `VIEWS`'a komutun özet şeklini ekle (yalnız gereken alanlar, dizeler kalıpla).
2. Gerekirse `ERRORS`'a sabit metinli hata kodu ekle.
3. Komutta `if json_out: run_json("<komut>", lambda: ...)`.
4. Testte çıktıyı `tests/agent_privacy.py::assert_agent_safe(res.stdout, ..., stderr=res.stderr)` ile denetle.

## Komutlar

### `histoai status [YOL] --json`

`YOL`: proje klasörü ya da `histoai analyze --out` klasörü (varsayılan: bulunulan klasör); kendisi ve iki alt düzeyi taranır. Koşu yoksa `not_found` (3).

`summary.runs[]` (en yenisi önce): `run_id`, `state` (`running` / `done` / `failed` / `unknown`), `stain`, `sections_done`, `sections_total`, `sections_failed` (yalnız `done` iken; koşu kaydındaki hatalı kesit sayısı, adları ve hata metinleri gitmez), `duration_s`, `failed_section` (yalnız `failed` iken, `kesit-NN`). `unknown`: canlı önizleme kapalıyken kayıt yok (koşu sürüyor ya da yarıda kesildi).

### `histoai propose --set KEY=VALUE ... --rationale METIN [--expected METIN] [--stain wga_ib4] [--path PROJE] --json`

Ayar önerisi yazar: `<proje>/.histoai/proposals/<id>.json` (id, created, stain, diff `{anahtar: {old, new}}`, rationale, expected_effect, status `bekliyor`, decision). Ayarlara dokunmaz. `KEY` boyanın parametre modelindeki noktalı anahtardır (`segmentation.threshold_scale`), `VALUE` JSON. Bilinmeyen boya/anahtar, geçersiz değer, boş fark ya da 1000 karakterden uzun metin: `invalid_proposal` (2). Başarıda çıkış kodu **5** (onay bekliyor), `ok: true`. `summary`: `proposal_id`, `status`, `changed_keys` (değerler gitmez).

### `histoai proposals [PROJE] --json`

`summary.proposals[]`: `proposal_id`, `status` (`bekliyor` / `onaylandı` / `reddedildi` / `kapıdan geçti` / `kapıda kaldı`), `stain`, `changed_keys`, `n_changes`; `summary.counts`: durum başına sayı. Gerekçe ve ayar değerleri gitmez. Proje klasörü yoksa `project_not_found` (3).

CLI'da onay komutu ve gizli bayrak yoktur; `onaylandı`/`reddedildi` durumunu yalnız UI sayfası (`ui/app.py` "Agent proposals", `proposals.decide`) verir ve kararı koşu kimliği ile o andaki ayar görüntüsüyle kaydeder. Analiz öneri dosyalarını okumaz; onaylı önerinin aday koşusu #10'un işidir.

### `histoai roi-accuracy [PROJE] --json`

ROI sınıflandırıcısının doğruluğunu hayvan bazında çapraz doğrulamayla (aynı hayvan hiçbir katmanda hem eğitim hem testte değil) `02_hitl_crops/roi_memory.json` etiketlerinden hesaplar. `summary`: `method` (`classifier` / `not enough labels`), `accuracy` (katmanlar üzerinden havuzlanmış; yetersiz etikette `null`), `n_labels`, `n_animals`, `n_folds`. Etiket sayısı `MIN_LABELS` altındaysa, 2'den az hayvan ya da tek sınıf varsa hata değil `not enough labels` özeti döner (çıkış kodu 0). Katman, hayvan ya da karo bazında değer ve hayvan adı gitmez; yalnız UI ("ROI classifier accuracy") katman doğruluklarını yerelde gösterir. Hayvan, hafıza kaydının `section_id` alanından (`<hayvan>/<kesit>`) alınır; bu biçimde olmayan kayıtlar (`manual`, boş) dışarıda kalır. Proje klasörü yoksa `project_not_found` (3).
