"""Ajanın ayar önerileri: proje klasöründe ``.histoai/proposals/<id>.json`` dosyaları.

Ajan yalnız önerir (``histoai propose``); ``bekliyor`` -> ``onaylandı``/``reddedildi`` geçişini
yalnız UI yapar (``decide``, kararı proje dışındaki anahtarla imzalar: approval.py). CLI hiçbir yolda
``decide`` çağırmaz; analiz öneri dosyalarını okumaz. Onaylı öneri ``histoai proposal-run`` ile aday
olarak koşar ve kapıya girer (candidate.py); kapıdan geçen fark imzalı proje varsayılanına
(``.histoai/defaults.json``, defaults.py) yazılır ve analiz yalnız onu okur.
"""

from histoai.proposals.store import (
    APPROVED,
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

__all__ = ["APPROVED", "ID_RE", "PENDING", "STATUSES", "Proposal", "create_proposal", "decide", "latest_run_id",
           "list_proposals", "shown_hash"]
