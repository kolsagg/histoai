# Bağımlılıklar
Things that break silently when something else changes. Checked by `python ~/.claude/skills/proje-baslat/doktor.py .`
An entry without `kontrol:` is only documentation. Commands run from the project root in Git Bash; exit 0 means healthy.

```
- <what> -> <depends on>
  kontrol: <bash command>
  bozuksa: <what to do when red>
```

## Kayıt

- `histoai status` (src/histoai/agent/status.py) -> analyze çıktı dosyaları (core/engine.py: `params_<boya>.json`, `_runs/analyze_run_*.json` içindeki `parameters.n_sections` / `failed_sections`, qc/live_progress.py `live_progress.json` durumları)
  kontrol: PYTHONPATH=src "$(ls .venv/Scripts/python.exe .venv/bin/python 2>/dev/null | head -1)" -m pytest -q -p no:cacheprovider tests/test_agent_cli.py -k "finished_run or failed_run or running_run or failed_sections"
  bozuksa: status.py içindeki dosya adlarını ve durum değerlerini motordaki yeni adlarla eşitle; testi değiştirme
- `--json` kipi günlük klasörü (src/histoai/agent/json_mode.py `LOG_DIR`, hedef projenin altında: `target_project` komutun `path` / `sheet` parametre adlarına bakar) -> proje düzeni (src/histoai/ui/core.py `PROJECT_SUBDIRS["analysis"]`, izin dosyası bu klasörü ajana kapatır)
  kontrol: grep -q '"analysis": "01_analysis"' src/histoai/ui/core.py && grep -q 'LOG_DIR = "01_analysis"' src/histoai/agent/json_mode.py && PYTHONPATH=src "$(ls .venv/Scripts/python.exe .venv/bin/python 2>/dev/null | head -1)" -m pytest -q -p no:cacheprovider tests/test_agent_cli.py -k "json_log_goes or sends_logs"
  bozuksa: LOG_DIR'i yeni analiz klasörü adına çek; günlük dosyası izin dosyasının kapattığı bir klasörde kalmalı
- Öneri kimliği ve durum kalıbı (src/histoai/agent/view.py `PROPOSAL_ID`, `PROPOSAL_STATUS`) -> öneri deposu (src/histoai/proposals/store.py `ID_RE`, `STATUSES`)
  kontrol: PYTHONPATH=src "$(ls .venv/Scripts/python.exe .venv/bin/python 2>/dev/null | head -1)" -m pytest -q -p no:cacheprovider tests/test_proposals.py -k "propose_json or proposals_json"
  bozuksa: iki tarafı eşitle; kalıp uymazsa alan ajan çıktısından sessizce düşer
- Eval ölçüm -> program sütunu eşlemesi (src/histoai/eval/tables.py `PROGRAM_COLUMNS`) -> eklentilerin kesit tablosu sütun adları (`plugins/*` `key_metrics` / `ratio_metrics`); bir sütun yeniden adlandırılırsa o ölçüm `eval compare`de sessizce eşleşmez
  kontrol: PYTHONPATH=src "$(ls .venv/Scripts/python.exe .venv/bin/python 2>/dev/null | head -1)" -c "from histoai.eval.tables import PROGRAM_COLUMNS as P; from histoai.plugins import available_plugins as a; cols={c for p in a().values() for c in (*p.key_metrics, *p.ratio_metrics)}; bad=set(P.values())-cols; print(bad or 'ok'); raise SystemExit(bool(bad))"
  bozuksa: PROGRAM_COLUMNS değerini eklentinin yeni sütun adına çek; eklentiyi eval için geri adlandırma
- Kapı dosyaları (src/histoai/eval/split.py `split.json`, eval/gate.py `gate_sets.json`; hayvan ve kesit kimliği içerir) -> proje düzeni `PROJECT_SUBDIRS["manual"]` (`05_manual`) ve izin dosyası (ui/core.py `write_deny_rules`, bütün proje alt klasörlerini ajana kapatır); klasör adı ya da deny kuralı değişirse ayrım dosyası ajana açılır
  kontrol: PYTHONPATH=src "$(ls .venv/Scripts/python.exe .venv/bin/python 2>/dev/null | head -1)" -m pytest -q -p no:cacheprovider tests/test_eval_gate.py -k denied_to_the_agent
  bozuksa: kapı dosyalarını yine deny kuralı olan bir klasöre yaz (`_project()` `05_manual`i verir); testi değiştirme
- Onay imza anahtarı yolu (src/histoai/proposals/approval.py `DEFAULT_KEY` = `~/.histoai/approval.key`) -> izin dosyası kuralları (src/histoai/project_permissions.py `Read(~/.histoai/**)`, `Edit(~/.histoai/**)`); anahtar başka yere taşınırsa ajanın Read aracı onu okuyup onay uydurabilir
  kontrol: grep -q 'Path("~/.histoai/approval.key")' src/histoai/proposals/approval.py && grep -q '"Read(~/.histoai/\*\*)"' src/histoai/project_permissions.py
  bozuksa: deny kuralını anahtarın yeni klasörüne çek (ya da anahtarı geri taşı); HISTOAI_APPROVAL_KEY ile taşınan klasör proje açılırken ayrıca kapatılır (`_rule_path`)
- Aday koşu klasörü (src/histoai/proposals/candidate.py `CANDIDATES` = `.histoai/candidates`, kesit bazında sonuç ve hayvan adlı günlük içerir) -> izin dosyası kuralı (project_permissions.py `Read(/.histoai/candidates/**)`)
  kontrol: grep -q 'CANDIDATES = "candidates"' src/histoai/proposals/candidate.py && grep -q '"Read(/.histoai/candidates/\*\*)"' src/histoai/project_permissions.py
  bozuksa: iki adı eşitle; aday sonuçları ajana kapalı bir klasörde kalmalı
- `histoai analyze` proje varsayılanını ve model kaydını (`03_models`, hitl/registry.py `project_models_dir`) numune listesinin klasöründen okur (cli.py `project_defaults(sheet.parent, ...)`) -> proje düzeni (ui/core.py `ProjectPaths.sample_sheet` = `<kök>/sample_sheet.csv`) ve aday koşu (candidate.py numune listesini o yoldan verir); liste alt klasöre taşınırsa kapıdan geçen ayarlar sessizce uygulanmaz
  kontrol: PYTHONPATH="$PWD/src" "$(ls .venv/Scripts/python.exe .venv/bin/python 2>/dev/null | head -1)" -m pytest -q -p no:cacheprovider tests/test_proposals_run.py tests/test_model_best.py -k "real_analysis or project_registry or advances_best"
  bozuksa: analyze'ın proje kökünü bulduğu yolu yeni düzene çek; testi değiştirme
- `histoai explain` (src/histoai/agent/explain.py) -> koşu kaydı `_runs/analyze_run_*.json` `parameters.plugin_params` (core/engine.py) ve model kaydı `best.json` (hitl/registry.py `BEST_FILE`); kayıt biçimi değişirse ayar ve model ajana sessizce eksik gider
  kontrol: PYTHONPATH=src "$(ls .venv/Scripts/python.exe .venv/bin/python 2>/dev/null | head -1)" -m pytest -q -p no:cacheprovider tests/test_explain.py tests/test_model_best.py
  bozuksa: explain.py `_flatten` girdisini motorun yazdığı yeni kayıt şekline çek; testi değiştirme
- Skill komut listesi (`.claude/skills/histoai/SKILL.md` içindeki `histoai ...` komutları) -> CLI komutları (src/histoai/cli.py, agent komutları); komut yeniden adlandırılır ya da silinirse skill ajana var olmayan komutu öğretir
  kontrol: PYTHONPATH=src "$(ls .venv/Scripts/python.exe .venv/bin/python 2>/dev/null | head -1)" -m pytest -q -p no:cacheprovider tests/test_skill_commands.py
  bozuksa: SKILL.md komut listesini yeni komut adlarına çek (değişiklik öneri + kapı + onay yolundan geçer); testi değiştirme
- Numune listesi adı ve yedek klasörü (ui/core.py `ProjectPaths.sample_sheet` = `<kök>/sample_sheet.csv`, `save_project_sheet` yedeği `.histoai/sheet_backups`; hayvan/kesit kimliği, grup etiketi, görüntü yolu içerir) -> izin dosyası kuralları (project_permissions.py `Read(/sample_sheet.csv)`, `Read(/.histoai/sheet_backups/**)`); ad ya da klasör değişirse liste ajana açılır
  kontrol: grep -q 'self.root / "sample_sheet.csv"' src/histoai/ui/core.py && grep -q '"sheet_backups"' src/histoai/ui/core.py && grep -q '"Read(/sample_sheet.csv)", "Read(/.histoai/sheet_backups/\*\*)"' src/histoai/project_permissions.py
  bozuksa: deny kurallarını listenin yeni adına/klasörüne çek
- Anonim kesit kodu evreni (src/histoai/eval/codes.py `code_table`: `<proje>/sample_sheet.csv`) -> `histoai status` hatalı kesit kodu, canlı kayıttaki `section` = `hayvan/kesit` (qc/live_progress.py `start_section` çağrısı core/engine.py'de); kayıt biçimi ya da liste adı değişirse status, suggest ve report aynı kesite farklı kod verir ya da `failed_section` sessizce düşer
  kontrol: PYTHONPATH="$PWD/src" "$(ls .venv/Scripts/python.exe .venv/bin/python 2>/dev/null | head -1)" -m pytest -q -p no:cacheprovider tests/test_eval_codes.py
  bozuksa: `section` biçimini ya da liste yolunu iki tarafta eşitle; testi değiştirme
