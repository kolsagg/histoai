# Ajan CLI sözleşmesi (`--json`)

Ajan (Claude Code) histoai'yi `--json` bayrağıyla çalıştırır. Kod: `src/histoai/agent/`.

## Zarf

`--json` verildiğinde stdout'a yalnız tek satırlık bir JSON zarfı yazılır; günlükler stderr'e gider.

```json
{"ok": true, "command": "status", "run_id": null, "summary": {"runs": [...]}, "error": null}
```

- `ok`: komut başarılı mı.
- `command`: çalışan komut.
- `run_id`: komut bir koşu ürettiyse kimliği (`analyze_run_<UTC>`), yoksa `null`.
- `summary`: komutun özeti; yalnız izin listesindeki alanlar (aşağıda). Hata varsa `null`.
- `error`: `{code, message, suggestion}` ya da `null`. Metinler sabittir (`ERRORS`); istisna metni ve dosya yolu ajana gitmez, beklenmeyen hatada yalnız istisna türü gider.

Hatalı bayrak gibi argüman hatalarını Click yakalar: çıkış kodu 2, stdout boş, açıklama stderr'de.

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
4. Testte çıktıyı `tests/agent_privacy.py::assert_agent_safe` ile denetle.

## Komutlar

### `histoai status [YOL] --json`

`YOL`: proje klasörü ya da `histoai analyze --out` klasörü (varsayılan: bulunulan klasör); kendisi ve iki alt düzeyi taranır. Koşu yoksa `not_found` (3).

`summary.runs[]` (en yenisi önce): `run_id`, `state` (`running` / `done` / `failed` / `unknown`), `stain`, `sections_done`, `sections_total`, `duration_s`, `failed_section` (yalnız `failed` iken, `kesit-NN`). `unknown`: canlı önizleme kapalıyken kayıt yok (koşu sürüyor ya da yarıda kesildi).
