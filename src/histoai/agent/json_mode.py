"""``--json`` kipinde stdout'a yalnız zarf, stderr'e hiçbir şey gitmez (karar B1).

Ajan komutları kabukta çalıştırdığı için stderr'i de okur. Bu kipte günlükler, Python
uyarıları ve stderr'e yazılan her şey komutun hedeflediği projenin ``01_analysis/agent.log`` dosyasına
gider (proje izin dosyası bu klasörü ajana kapatır); proje bilinmiyorsa ya da klasör yoksa atılır.
Çalışma klasörüne bakılmaz: ajan her yerde ``01_analysis`` açıp günlüğü okuyabilirdi. Click'in argüman
hataları (argüman değerini yineleyebilir) sabit metinli ``bad_args`` zarfına dönüşür.
"""

from __future__ import annotations

import contextlib
import logging
import os
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import IO, Any, NoReturn

import typer

from histoai.agent.contract import AgentError, ExitCode, envelope

# ui/core.py PROJECT_SUBDIRS["analysis"] ile aynı (BAGIMLILIKLAR.md)
LOG_DIR = "01_analysis"
LOG_NAME = "agent.log"


def target_project(command: Any, argv: list[str]) -> Path | None:  # noqa: ANN401 - typer'ın Click komutu
    """Komutun hedeflediği proje kökü: ``path`` argümanı/seçeneği ya da ``sheet``in klasörü (yoksa ``None``)."""
    rest = list(argv)
    while rest and rest[0] in getattr(command, "commands", {}):  # alt komut grubu (eval ...)
        command, rest = command.commands[rest[0]], rest[1:]
    try:  # yalnız ayrıştırma: geri çağrı (--help) çalışmaz, varsayılanlar (path=".") dolar
        params = command.make_context(command.name, rest, resilient_parsing=True).params
    except Exception:  # noqa: BLE001 - ayrıştırılamayan komut asıl koşuda bad_args olur; günlük atılır
        return None
    if isinstance(params.get("sheet"), Path):
        return params["sheet"].parent
    return params["path"] if isinstance(params.get("path"), Path) else None


@contextlib.contextmanager
def _quiet_stderr(project: Path | None) -> Iterator[IO[str]]:
    log_dir = project / LOG_DIR if project is not None else None
    # shortcut: yalnız Python düzeyindeki stderr yönlendirilir; C kütüphanelerinin doğrudan fd 2'ye
    # yazdığı satırlar yakalanmaz. Böyle bir sızıntı görülürse os.dup2 ile fd 2 de yönlendirilmeli.
    with (log_dir / LOG_NAME).open("a", encoding="utf-8") if log_dir and log_dir.is_dir() else open(os.devnull, "w") as fh:  # noqa: SIM115
        root = logging.getLogger()
        saved = root.handlers[:]
        handler = logging.StreamHandler(fh)
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        root.handlers = [handler]
        logging.captureWarnings(True)
        try:
            with contextlib.redirect_stderr(fh):
                yield fh
        finally:
            logging.captureWarnings(False)
            root.handlers = saved


def json_main(call: Callable[[], int | None], command: str, project: Path | None = None) -> NoReturn:
    """``call`` = Click'in ``main``i (standalone_mode=False). Çıkış kodunu sabit tabloya bağlar; günlük
    ``project`` (``target_project``) altına yazılır."""
    with _quiet_stderr(project):
        try:
            code = call() or 0
        except Exception as e:  # noqa: BLE001 - ayrıntı yalnız günlüğe
            logging.getLogger("histoai.agent").warning("--json mode error", exc_info=True)
            # typer kendi click kopyasını taşır, UsageError dışa açık değil: kodu (2) ile tanınır
            if isinstance(e, typer.TyperException) and getattr(e, "exit_code", None) == ExitCode.BAD_ARGS:
                err = AgentError("bad_args")
            else:
                err = AgentError("unexpected", kind=type(e).__name__)
            typer.echo(envelope(command, error=err))
            code = err.exit_code
    sys.exit(int(code))
