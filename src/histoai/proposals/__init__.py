"""Ajanın ayar önerileri: proje klasöründe ``.histoai/proposals/<id>.json`` dosyaları.

Ajan yalnız önerir (``histoai propose``); ``bekliyor`` -> ``onaylandı``/``reddedildi`` geçişini
yalnız UI yapar (``decide``). CLI hiçbir yolda ``decide`` çağırmaz; analiz de öneri dosyalarını
okumaz (onaylanan önerinin aday koşusu #10'un işi).
"""

from histoai.proposals.store import (
    ID_RE,
    PENDING,
    STATUSES,
    Proposal,
    create_proposal,
    decide,
    latest_run_id,
    list_proposals,
    shown_hash,
)

__all__ = ["ID_RE", "PENDING", "STATUSES", "Proposal", "create_proposal", "decide", "latest_run_id",
           "list_proposals", "shown_hash"]
