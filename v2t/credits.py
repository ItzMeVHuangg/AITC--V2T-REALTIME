"""Credit left on each API key, for the control page.

Only Deepgram lets an ordinary API key read the account balance. Anthropic, OpenAI and Google do not,
so for those the operator types the balance shown on the provider's billing page (on the control page,
or <PROVIDER>_CREDIT_USD in .env) and the app subtracts what it has spent since then (estimated from
list prices). "Hours left" divides what is left by this session's spending rate.
"""

from __future__ import annotations

import asyncio
import logging
import math
import os
import time
from typing import Awaitable, Callable

log = logging.getLogger(__name__)

DEEPGRAM_API = "https://api.deepgram.com/v1"
DEEPGRAM_REFRESH_S = 300  # live balance is re-read at most this often (unless the operator asks)
MIN_RATE_UPTIME_S = 300  # spending rate (and hours left) only after this much running time

PROVIDERS = {
    "deepgram": {"label": "Deepgram", "live": True,
                 "billing": "https://console.deepgram.com/",
                 "note": "Balance read live from Deepgram."},
    "anthropic": {"label": "Anthropic (Claude)", "live": False,
                  "billing": "https://console.anthropic.com/settings/billing",
                  "note": "Anthropic does not report the balance to API keys: type it from the billing page."},
    "openai": {"label": "OpenAI", "live": False,
               "billing": "https://platform.openai.com/settings/organization/billing/overview",
               "note": "OpenAI does not report the balance to API keys: type it from the billing page."},
    "gemini": {"label": "Google Gemini", "live": False,
               "billing": "https://aistudio.google.com/",
               "note": "Google does not report a balance to API keys (free tier has none): type it if you prepaid."},
}

KEY_ENV = {"deepgram": "DEEPGRAM_API_KEY", "anthropic": "ANTHROPIC_API_KEY",
           "openai": "OPENAI_API_KEY", "gemini": "GEMINI_API_KEY"}


class BalanceError(Exception):
    """The balance could not be read; the message is safe to show (it never contains the key)."""


async def fetch_deepgram_balance(api_key: str) -> tuple[float, str]:
    """(total balance, units) across the key's projects. Units are normally "usd"."""
    import httpx2 as httpx

    headers = {"Authorization": f"Token {api_key}"}
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(8.0, connect=5.0), headers=headers) as client:
            r = await client.get(f"{DEEPGRAM_API}/projects")
            _check(r)
            total, units = 0.0, set()
            for project in r.json().get("projects") or []:
                r = await client.get(f"{DEEPGRAM_API}/projects/{project['project_id']}/balances")
                _check(r)
                for b in r.json().get("balances") or []:
                    total += float(b.get("amount") or 0)
                    units.add(str(b.get("units") or "usd").lower())
    except (httpx.TransportError, httpx.TimeoutException) as e:
        raise BalanceError(f"network error ({type(e).__name__})") from None
    if len(units) > 1:
        raise BalanceError("balances in mixed units: " + ", ".join(sorted(units)))
    return total, (units.pop() if units else "usd")


def _check(r) -> None:
    if r.status_code == 200:
        return
    if r.status_code == 401:
        raise BalanceError("key rejected by Deepgram")
    if r.status_code == 403:
        raise BalanceError("this key may not read billing (needs a Member/Admin key): type the balance instead")
    raise BalanceError(f"HTTP {r.status_code}")


class CreditTracker:
    """Combines live balances, balances typed by the operator, and this session's spending."""

    def __init__(self, settings, usage: Callable[[], dict], uptime_s: Callable[[], float],
                 fetch_deepgram: Callable[[str], Awaitable[tuple[float, str]]] = fetch_deepgram_balance) -> None:
        self._settings = settings
        self._usage = usage
        self._uptime_s = uptime_s
        self._fetch_deepgram = fetch_deepgram
        # provider -> (balance typed, spent so far when it was typed); .env values count from the start
        self._manual: dict[str, tuple[float, float]] = {
            p: (usd, 0.0) for p, usd in (getattr(settings, "credits_usd", None) or {}).items()}
        self._dg: dict = {"amount": None, "units": "usd", "at": 0.0, "error": ""}
        self._dg_lock = asyncio.Lock()

    def _key(self, provider: str) -> str:
        attr = {"deepgram": "deepgram_api_key", "openai": "openai_api_key", "gemini": "gemini_api_key"}.get(provider)
        return (getattr(self._settings, attr, "") if attr else "") or os.getenv(KEY_ENV.get(provider, ""), "")

    def set_manual(self, provider: str, usd: float | None) -> None:
        """The operator typed the balance shown on the provider's billing page (None clears it)."""
        if usd is None:
            self._manual.pop(provider, None)
            return
        if not math.isfinite(usd) or usd < 0:
            raise ValueError("balance must be a positive number of US dollars")
        spent = self._usage().get(provider, {}).get("spent_usd", 0.0)
        self._manual[provider] = (float(usd), spent)
        log.info("Credit for %s set to $%.2f", provider, usd)

    async def _refresh_deepgram(self, force: bool) -> None:
        key = self._key("deepgram")
        if not key:
            return
        async with self._dg_lock:
            if not force and time.monotonic() - self._dg["at"] < DEEPGRAM_REFRESH_S and self._dg["at"]:
                return
            self._dg["at"] = time.monotonic()
            try:
                self._dg["amount"], self._dg["units"] = await self._fetch_deepgram(key)
                self._dg["error"] = ""
            except BalanceError as e:
                self._dg["error"] = str(e)
                log.warning("Deepgram balance: %s", e)
            except Exception as e:  # never let the control page break over this
                self._dg["error"] = f"could not read ({type(e).__name__})"
                log.exception("Deepgram balance")

    async def report(self, force: bool = False) -> dict:
        usage = self._usage()
        if "deepgram" in usage:
            await self._refresh_deepgram(force)
        uptime = self._uptime_s()
        rows = []
        for provider, used in usage.items():
            meta = PROVIDERS.get(provider, {"label": provider, "live": False, "billing": "", "note": ""})
            spent = used.get("spent_usd", 0.0)
            rate = spent / (uptime / 3600) if uptime >= MIN_RATE_UPTIME_S and spent > 0 else None
            row = {
                "provider": provider, "label": meta["label"], "roles": used.get("roles", []),
                "key_set": bool(self._key(provider)), "billing_url": meta["billing"], "note": meta["note"],
                "spent_usd": round(spent, 4), "rate_usd_per_hour": round(rate, 4) if rate else None,
                "remaining_usd": None, "source": None, "error": "",
            }
            if provider == "deepgram":
                row["error"] = self._dg["error"]
                if self._dg["amount"] is not None:
                    row["checked_s_ago"] = int(time.monotonic() - self._dg["at"])
                    if self._dg["units"] == "usd":
                        row.update(remaining_usd=round(self._dg["amount"], 4), source="live")
                    else:
                        row["note"] = f"Deepgram balance: {self._dg['amount']:g} {self._dg['units']}"
            if row["source"] is None and provider in self._manual:
                typed, spent_then = self._manual[provider]
                row.update(remaining_usd=round(typed - (spent - spent_then), 4), source="manual",
                           typed_usd=typed, spent_since_typed_usd=round(spent - spent_then, 4))
            if row["remaining_usd"] is not None and rate:
                row["hours_left"] = round(max(row["remaining_usd"], 0) / rate, 1)
            rows.append(row)
        return {"providers": rows, "usd_to_vnd": getattr(self._settings, "usd_to_vnd", 26000),
                "uptime_s": int(uptime)}
