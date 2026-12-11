"""CLI'nin ortak parçaları: ``--json`` seçeneği ve insan kipinde AgentError çıkışı."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Annotated

import typer

JsonOpt = Annotated[bool, typer.Option("--json", help="Agent mode: one JSON envelope on stdout, logs on "
                                       "stderr, fixed exit codes (docs/agent-cli.md).")]


@contextmanager
def agent_errors() -> Iterator[None]:
    """AgentError sabit metniyle stderr'e yazılır ve sabit çıkış koduyla çıkılır (insan kipi)."""
    from histoai.agent import AgentError

    try:
        yield
    except AgentError as e:
        typer.echo(f"{e.message} {e.suggestion}", err=True)
        raise typer.Exit(int(e.exit_code)) from e
