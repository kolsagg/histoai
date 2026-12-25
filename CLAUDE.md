# histoai

Arkadaşımın fare kalp/kas/yağ histoloji mikroskop görüntülerini sayısal ölçen Python programı (CLI `histoai` + Streamlit arayüzü); bu kopyada ölçüm doğruluğunu ve ajan kullanımını geliştiriyoruz.

## Proje kuralları
- Arkadaşın mikroskop görüntüleri hiçbir modele gösterilmez: ajanlar görüntü/veri dosyalarını (.png .jpg .tif .tiff .lif .czi .ome.tif .zarr .npy .npz .h5) ve `test_*-FLR/`, `runs/` klasörlerini açmaz, okumaz, hashlemez. CLI'ın `--json` çıktısında görüntü yolu olmaz (planlanan).
- Kod değişikliğinden önce arkadaşa "neyi neden değiştiriyorum" açıklanır ve onay alınır (Q7).
- Orijinal kopyalara dokunulmaz: `C:\Users\emrekolunsag\Downloads\histoai_mac_full_2026-12-11\histoai` ve `C:\Users\emrekolunsag\Desktop\histoai`.

## Where things live
- Shared language with the user: GLOSSARY.md (mattpocock-skills:domain-modeling). Look up the user's terms there first.
- Goals and done criteria: GOALS.md
- How the system is built now (components, data, deploy): ARCHITECTURE.md. Update it in the same change that alters the architecture.
- Product dump, open questions: notes.md
- Never-changing values: CONSTANTS.md (read before assuming any address, port, name, ID)
- Planned work: GitHub Issues (docs/agents/issue-tracker.md) · Unfinished work: BACKLOG.md (mandatory on interruption) · Finished, with evidence: DONE.md
- Decisions: docs/adr/ (agent writes `proposed`, only the user sets `accepted`)
- Silent-break dependencies: BAGIMLILIKLAR.md, checked by `python ~/.claude/skills/proje-baslat/doktor.py .` Whenever a change couples two things (same value in two places, a job naming a resource, an env var, an external endpoint, a patch an update will overwrite), add the entry with its check command in that same change, unasked.
- Our research: reports/ · Others' material: references/
- Roles: main model orchestrates, sub-agents execute (skill: fable-orchestration)

## Definition of done
Çalışırken `pytest -m "not slow"`, iş bitiminde bir kez tam `pytest`: arka planda, çıktı dosyaya, `tail` ile kesmeden. Yaklaşık 5 sn ve üzeri süren ya da yavaş bir hazırlığa (fixture) bağlı yeni test `@pytest.mark.slow` alır.

Tests with pass criteria set by the user, not by the agent. No tests written merely to pass. Show evidence (test output, diff) before claiming done, and write it on the DONE.md line.

## Agent skills

### Issue tracker

Issues live in GitHub Issues (`kolsagg/histoai`), via the `gh` CLI. See `docs/agents/issue-tracker.md`.

### Triage labels

The five canonical default labels (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`). See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: one `GLOSSARY.md` + `docs/adr/` at the repo root. See `docs/agents/domain.md`.
