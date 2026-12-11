"""``--json`` kipinde stdout'a yalnız zarf, stderr'e hiçbir şey gitmez (karar B1).

Ajan komutları kabukta çalıştırdığı için stderr'i de okur. Bu kipte günlükler, Python
uyarıları ve stderr'e yazılan her şey ``<çalışma klasörü>/01_analysis/agent.log`` dosyasına
gider (proje izin dosyası bu klasörü ajana kapatır); klasör yoksa atılır. Click'in argüman
hataları (argüman değerini yineleyebilir) sabit metinli ``bad_args`` zarfına dönüşür.
"""

from __future__ import annotations

import contextlib
import logging
import os
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import IO, NoReturn

import typer

from histoai.agent.contract import AgentError, ExitCode, envelope

# ui/core.py PROJECT_SUBDIRS["analysis"] ile aynı (BAGIMLILIKLAR.md)
LOG_DIR = "01_analysis"
LOG_NAME = "agent.log"


@contextlib.contextmanager
def _quiet_stderr() -> Iterator[IO[str]]:
    log_dir = Path.cwd() / LOG_DIR
    # shortcut: yalnız Python düzeyindeki stderr yönlendirilir; C kütüphanelerinin doğrudan fd 2'ye
    # yazdığı satırlar yakalanmaz. Böyle bir sızıntı görülürse os.dup2 ile fd 2 de yönlendirilmeli.
    with (log_dir / LOG_NAME).open("a", encoding="utf-8") if log_dir.is_dir() else open(os.devnull, "w") as fh:  # noqa: SIM115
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


def json_main(call: Callable[[], int | None], command: str) -> NoReturn:
    """``call`` = Click'in ``main``i (standalone_mode=False). Çıkış kodunu sabit tabloya bağlar."""
    with _quiet_stderr():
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
