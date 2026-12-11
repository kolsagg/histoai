"""Ajan görünümü: ajana giden her alan bu izin listesinden geçer (gizlilik tek noktada).

``VIEWS`` komut başına çıktının şeklini verir. Listede olmayan anahtar yazılmaz; yaprak
değer doğrulayıcıya uymuyorsa (yanlış tür, kalıba uymayan dize) o alan düşürülür. Yeni bir
``--json`` komutu yalnız buraya kendi girdisini ekler.

Yaprak doğrulayıcılar: ``int`` (tam sayı), ``float`` (sonlu sayı), ``re.Pattern`` (dizenin
tamamı kalıba uymalı), ``frozenset`` (izinli değerler). ``dict`` iç içe şekil, ``[şekil]``
liste demektir. ``None`` her alanda geçer (değer yok).
"""

from __future__ import annotations

import logging
import math
import re
from typing import Any

from histoai.eval.tables import MANUAL_COLUMNS, MEASUREMENTS

log = logging.getLogger("histoai.agent")

RUN_ID = re.compile(r"analyze_run_\d{8}T\d{6}Z")
SECTION_CODE = re.compile(r"kesit-\d{2,}")
PLUGIN_KEY = re.compile(r"[a-z][a-z0-9_]{0,31}")
PROPOSAL_ID = re.compile(r"prop_\d{8}T\d{6}Z_[0-9a-f]{4}")
SETTING_KEY = re.compile(r"[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)*")  # yalnız anahtar, değer ajana gitmez
MODEL_NAME = re.compile(r"[a-z0-9_]+(/[a-z0-9_]+/(v\d{3,}|latest|best|default))?")  # yerleşik ad ya da kayıt sürümü
PROPOSAL_STATUS = frozenset({"bekliyor", "onaylandı", "reddedildi", "kapıdan geçti", "kapıda kaldı"})

VIEWS: dict[str, dict[str, Any]] = {
    "status": {"runs": [{
        "run_id": RUN_ID,
        "state": frozenset({"running", "done", "failed", "unknown"}),
        "stain": PLUGIN_KEY,
        "sections_done": int,
        "sections_total": int,
        "sections_failed": int,
        "duration_s": float,
        "failed_section": SECTION_CODE,
    }]},
    "eval template": {
        "columns": [frozenset(MANUAL_COLUMNS)],
        "measurements": [frozenset(MEASUREMENTS)],
        "files_written": int,
    },
    # yalnız ölçüm başına toplamlar; sapma ve uyum aralığı ölçüm biriminde olduğu için yerel dosyada kalır
    "eval compare": {
        "measurements": [{
            "measurement": frozenset(MEASUREMENTS),
            "n_sections": int,
            "n_animals": int,
            "n_sections_eligible": int,  # yalnız sayılar verilmediğinde: elle ölçülmüş uygun kesit sayısı
            "percent_error": float,
            "ccc": float,
            "direction": frozenset({"over", "under", "none"}),
        }],
        "manual_rows_unused": int,
        # ayrım varsa yalnız ayarlama hayvanları; MIN_ANIMALS altında ölçüm sayıları verilmez
        "status": frozenset({"ok", "veri yetmiyor"}),
        "scope": frozenset({"tune", "all"}),
        "min_animals": int,
    },
    "propose": {"proposal_id": PROPOSAL_ID, "status": PROPOSAL_STATUS, "changed_keys": [SETTING_KEY]},
    "proposals": {"proposals": [{"proposal_id": PROPOSAL_ID, "status": PROPOSAL_STATUS, "stain": PLUGIN_KEY,
                                 "changed_keys": [SETTING_KEY], "n_changes": int}],
                  "counts": {k: int for k in sorted(PROPOSAL_STATUS)}},
    # yalnız toplam sayılar: hayvan ya da karo bazında değer yok
    "roi-accuracy": {"method": frozenset({"classifier", "not enough labels"}), "accuracy": float,
                     "n_labels": int, "n_animals": int, "n_folds": int},
    # yalnız küme büyüklükleri: hayvan kimliği yerel dosyada (05_manual/split.json) kalır
    "eval split": {"state": frozenset({"created", "unchanged", "extended"}), "n_tune": int, "n_test": int,
                   "n_added": int, "test_fraction": float, "seed": int},
    # karar, ölçüm başına toplam puan ve yön, sayılar; hayvan ya da kesit bazında değer yok
    # serbest kapı: test hayvanlarında açık kahin olmasın diye yalnız karar, nedenler ve sayılar (hata, güven
    # aralığı, ölçüm başına değişim yok); ayrıntı UI'da 05_manual/gate_result.json'dan
    "eval gate": {
        "decision": frozenset({"geçti", "kaldı", "veri yetmiyor"}),
        "reasons": [frozenset({"improved", "worse_measurement", "worse_old_set", "missing_sections",
                               "too_few_animals", "ci_covers_zero"})],
        "measurements": [{
            "measurement": frozenset(MEASUREMENTS),
            "n_animals": int,
            "n_sections": int,
        }],
        "n_test_animals": int,
        "n_unassigned_animals": int,
        "n_sections_missing": int,
        "old_sets": {"n_sets": int, "n_checked": int, "n_worse": int},
        "more_animals": int,
        "more_sections": int,
        "ci_level": float,
        "n_bootstrap": int,
        "min_animals": int,
    },
    # yalnız sayısal/mantıksal ayarlar ve model adı-sürümü; metin ayarları (yol, ad olabilir) yalnız sayılır
    "explain": {
        "run_id": RUN_ID,
        "stain": PLUGIN_KEY,
        "n_sections": int,
        "backend": frozenset({"classical", "cellpose"}),
        "model": {"kind": frozenset({"builtin", "registry", "file"}), "name": MODEL_NAME},
        "settings": [{"key": SETTING_KEY, "value": float}],
        "flags": [{"key": SETTING_KEY, "value": bool}],
        "n_other_settings": int,
    },

    # yalnız toplamlar: kesit ya da hayvan bazında değer yok
    "eval points": {"n_sections": int, "n_animals": int, "n_sections_missing": int, "tp": int, "fp": int, "fn": int,
                    "tolerance_um": float, "f1": float, "count_error_percent": float,
                    "direction": frozenset({"over", "under", "none"}),
                    "status": frozenset({"ok", "veri yetmiyor"}), "scope": frozenset({"tune", "all"}),
                    "min_animals": int},
    # yalnız anonim kesit kodu ve neden; gerçek adlar yerelde (05_manual/suggested_sections.csv)
    "eval suggest": {"sections": [{"code": SECTION_CODE, "reason": frozenset({"looks_wrong", "random"})}],
                     "n_suggested": int, "n_looks_wrong": int, "n_random": int, "n_candidates": int,
                     "n_already_measured": int, "scope": frozenset({"tune", "all"}), "seed": int},
}


# aday koşu + kapı (araştırmacının onayladığı tek değerlendirme): öneri durumu, kapı kararı ve ölçüm başına toplamlar
VIEWS["proposal-run"] = {"proposal_id": PROPOSAL_ID, "status": PROPOSAL_STATUS,
                         **{k: VIEWS["eval gate"][k] for k in ("decision", "reasons", "n_test_animals")},
                         "measurements": [{
                             "measurement": frozenset(MEASUREMENTS),
                             "n_animals": int,
                             "n_sections": int,
                             "current_error": float,
                             "candidate_error": float,
                             "ci_low": float,
                             "ci_high": float,
                             "change": frozenset({"better", "worse", "no_change", "too_few_animals"}),
                             "direction": frozenset({"over", "under", "none"}),
                             "threshold": float,
                             "more_test_animals": int,
                         }]}


def section_code(index: int) -> str:
    """Kesitin koşudaki 1 tabanlı sırasından anonim kod (``kesit-07``). Gerçek adla eşleşme
    yalnız yerelde (UI) gösterilir; ajana yalnız bu kod gider."""
    return f"kesit-{index:02d}"


def _leaf_ok(value: Any, rule: Any) -> bool:
    if rule is bool:
        return isinstance(value, bool)
    if isinstance(value, bool):
        return False  # bool bir int alt türü; yalnız bool kuralı bool kabul eder
    if rule is int:
        return isinstance(value, int)
    if rule is float:
        return isinstance(value, int | float) and math.isfinite(value)
    if isinstance(rule, re.Pattern):
        return isinstance(value, str) and rule.fullmatch(value) is not None
    if isinstance(rule, frozenset):
        return isinstance(value, str) and value in rule
    raise TypeError(f"unknown allow-list rule {rule!r}")


def _filter(value: Any, shape: Any, where: str) -> tuple[bool, Any]:
    if value is None:
        return True, None
    if isinstance(shape, dict):
        if not isinstance(value, dict):
            return False, None
        out = {}
        for key, sub in shape.items():
            if key in value:
                ok, v = _filter(value[key], sub, f"{where}.{key}")
                if ok:
                    out[key] = v
                else:
                    log.warning("agent view: dropped %s (not allowed)", f"{where}.{key}")
        return True, out
    if isinstance(shape, list):
        if not isinstance(value, list):
            return False, None
        return True, [v for ok, v in (_filter(x, shape[0], f"{where}[]") for x in value) if ok]
    return _leaf_ok(value, shape), value


def agent_view(command: str, summary: dict[str, Any] | None) -> dict[str, Any] | None:
    """``summary``nin yalnız izin listesindeki kısmı. Listesi olmayan komut hata verir."""
    shape = VIEWS[command]
    ok, out = _filter(summary, shape, command)
    return out if ok else {}


def allowed_run_id(run_id: str | None) -> str | None:
    return run_id if run_id is None or _leaf_ok(run_id, RUN_ID) else None
