"""Ajan CLI sözleşmesi: JSON zarfı, sabit çıkış kodları, sabit hata metinleri.

``--json`` verildiğinde stdout'a yalnız tek satır zarf yazılır::

    {"ok": bool, "command": str, "run_id": str|null, "summary": {...}|null,
     "error": {"code", "message", "suggestion"}|null}

Günlükler stderr'e gider. Belge: docs/agent-cli.md. Çıkış kodları değiştirilmez.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from enum import IntEnum
from typing import Any, NoReturn

import typer

from histoai.agent.view import SECTION_CODE, agent_view, allowed_run_id

log = logging.getLogger("histoai.agent")


class ExitCode(IntEnum):
    OK = 0
    UNEXPECTED = 1
    BAD_ARGS = 2
    NOT_FOUND = 3
    GATE_FAILED = 4
    AWAITING_APPROVAL = 5


# Hata metinleri de izin listesidir: serbest metin (istisna metni, yol) ajana gitmez.
# kod -> (çıkış kodu, mesaj, öneri). Mesajdaki {alan}lar yalnız PARAMS kalıplarıyla doldurulur.
ERRORS: dict[str, tuple[ExitCode, str, str]] = {
    "not_found": (ExitCode.NOT_FOUND, "No histoai analysis run found at the given path.",
                  "Pass the project folder or the folder given to `histoai analyze --out`."),
    "unexpected": (ExitCode.UNEXPECTED, "Unexpected error ({kind}).",
                   "Ask the researcher to check 01_analysis/agent.log or rerun the command without --json locally."),
    "bad_args": (ExitCode.BAD_ARGS, "Invalid command-line arguments.",
                 "Run `histoai <command> --help` to see the valid arguments and options."),
    "manual_not_found": (ExitCode.NOT_FOUND, "No manual measurement table (or the given column map) found.",
                         "Run `histoai eval template` and ask the researcher to fill "
                         "05_manual/manual_measurements.csv, or pass --manual / --map."),
    "run_outside_analysis": (ExitCode.BAD_ARGS, "Analysis runs must be inside the project's 01_analysis/ folder.",
                             "Pass run folders under 01_analysis/, or ask the researcher to run the analysis "
                             "from the UI."),
    "manual_outside_project": (ExitCode.BAD_ARGS, "The manual table and the column map must be inside the "
                               "project's 05_manual/ folder.",
                               "Leave out --manual / --map to use 05_manual/, or ask the researcher to put the "
                               "files into 05_manual/."),
    "manual_bad_format": (ExitCode.BAD_ARGS, "The manual measurement table or its column map could not be read "
                          "(missing columns, unreadable map or non-numeric values).",
                          "Ask the researcher to map their column headers in 05_manual/columns.yaml "
                          "and check the value column."),
    "eval_no_match": (ExitCode.NOT_FOUND, "No manual measurement matched a program section "
                      "(animal, section, measurement).",
                      "Ask the researcher to check that animal and section ids match the sample sheet and that "
                      "measurement names are mapped in 05_manual/columns.yaml."),
    "invalid_proposal": (ExitCode.BAD_ARGS, "Invalid proposal (unknown stain, unknown setting key, invalid value, "
                         "empty diff or text too long).",
                         "Use dotted keys of the stain's parameter model and values it accepts; texts up to 1000 characters."),
    "project_not_found": (ExitCode.NOT_FOUND, "Project folder not found.", "Pass an existing project folder."),
    "split_too_few_animals": (ExitCode.NOT_FOUND, "The manual measurement table has fewer than two animals; "
                              "there is nothing to split.",
                              "Ask the researcher to fill 05_manual/manual_measurements.csv, then run "
                              "`histoai eval split`."),
    "split_not_found": (ExitCode.NOT_FOUND, "No frozen animal split in this project.",
                        "Run `histoai eval split` once before `histoai eval gate`."),
    "proposal_not_found": (ExitCode.NOT_FOUND, "No proposal with this id in the project.",
                           "Run `histoai proposals --json` to see the proposal ids."),
    "proposal_not_approved": (ExitCode.AWAITING_APPROVAL, "Only a proposal approved in the UI and not yet run "
                              "through the gate can be run as a candidate.",
                              "Check its status with `histoai proposals --json`; ask the researcher to approve "
                              "pending proposals in the UI. A gated proposal is not run again: propose anew."),
    "approval_invalid": (ExitCode.AWAITING_APPROVAL, "The approval of this proposal could not be verified "
                         "(the proposal file was changed or the approval was not given in the UI).",
                         "Do not edit files under .histoai/; ask the researcher to review the proposal in the UI."),
    "defaults_invalid": (ExitCode.BAD_ARGS, "The project default settings file (.histoai/defaults.json) was "
                         "changed outside histoai or its signature key is missing.",
                         "Ask the researcher to restore the file or remove it to return to the plugin defaults."),
    "candidate_run_failed": (ExitCode.UNEXPECTED, "The candidate or current analysis run failed.",
                             "Ask the researcher to check the run logs under .histoai/candidates/ in the UI; "
                             "do not open the run logs or the sample sheet yourself."),
    "points_not_found": (ExitCode.NOT_FOUND, "No capillary point table in this project.",
                         "Ask the researcher to mark capillary points into 05_manual/capillary_points.csv "
                         "(columns hayvan, kesit, x_um, y_um)."),
    "points_bad_format": (ExitCode.BAD_ARGS, "The capillary point table could not be read "
                          "(missing columns or non-numeric coordinates).",
                          "Ask the researcher to use the columns hayvan, kesit, x_um, y_um with numeric micrometre values."),
}
PARAMS: dict[str, re.Pattern[str]] = {
    "kind": re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}"),  # istisna sınıfı adı
    "section": SECTION_CODE,
}


class AgentError(Exception):
    """Ajana ``ERRORS`` içindeki sabit metinle dönen hata."""

    def __init__(self, code: str, **params: str) -> None:
        self.exit_code, message, self.suggestion = ERRORS[code]
        for k, v in params.items():
            if not PARAMS[k].fullmatch(v):
                raise ValueError(f"error parameter {k!r} is not allowed for the agent")
        self.code = code
        self.message = message.format(**params)
        super().__init__(self.message)

    def as_dict(self) -> dict[str, str]:
        return {"code": self.code, "message": self.message, "suggestion": self.suggestion}


def envelope(command: str, summary: dict[str, Any] | None = None, *, run_id: str | None = None,
             error: AgentError | None = None) -> str:
    return json.dumps({"ok": error is None, "command": command, "run_id": allowed_run_id(run_id),
                       "summary": None if error else agent_view(command, summary),
                       "error": error.as_dict() if error else None})


def run_json(command: str, fn: Callable[[], dict[str, Any] | tuple]) -> NoReturn:
    """``fn``i çalıştırır, sonucu ya da hatayı zarf olarak stdout'a yazar ve sabit kodla çıkar.
    ``fn`` özet, (özet, run_id) ya da (özet, run_id, çıkış kodu) döndürür (başarılı ama onay bekleyen
    komut 5 verir)."""
    try:
        out = fn()
        summary, run_id, *rest = out if isinstance(out, tuple) else (out, None)
        text, code = envelope(command, summary, run_id=run_id), (rest[0] if rest else ExitCode.OK)
    except AgentError as e:
        text, code = envelope(command, error=e), e.exit_code
    except Exception as e:  # noqa: BLE001 - ajana yalnız istisna türü gider, metin (yol/ad içerebilir) gitmez
        log.exception("unexpected error in --json mode")  # yalnız günlük dosyasına (json_mode)
        err = AgentError("unexpected", kind=type(e).__name__)
        text, code = envelope(command, error=err), err.exit_code
    typer.echo(text)
    raise typer.Exit(int(code))
