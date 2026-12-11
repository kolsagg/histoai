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
- `--json` kipi günlük klasörü (src/histoai/agent/json_mode.py `LOG_DIR`) -> proje düzeni (src/histoai/ui/core.py `PROJECT_SUBDIRS["analysis"]`, izin dosyası bu klasörü ajana kapatır)
  kontrol: grep -q '"analysis": "01_analysis"' src/histoai/ui/core.py && grep -q 'LOG_DIR = "01_analysis"' src/histoai/agent/json_mode.py
  bozuksa: LOG_DIR'i yeni analiz klasörü adına çek; günlük dosyası izin dosyasının kapattığı bir klasörde kalmalı
- Öneri kimliği ve durum kalıbı (src/histoai/agent/view.py `PROPOSAL_ID`, `PROPOSAL_STATUS`) -> öneri deposu (src/histoai/proposals/store.py `ID_RE`, `STATUSES`)
  kontrol: PYTHONPATH=src "$(ls .venv/Scripts/python.exe .venv/bin/python 2>/dev/null | head -1)" -m pytest -q -p no:cacheprovider tests/test_proposals.py -k "propose_json or proposals_json"
  bozuksa: iki tarafı eşitle; kalıp uymazsa alan ajan çıktısından sessizce düşer
