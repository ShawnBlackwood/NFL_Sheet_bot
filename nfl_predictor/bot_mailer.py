"""Gameday email: the bots' best plays for tomorrow, sent to everyone the NFL Spreadsheet is shared with.

Who gets it: every person on the sheet's sharing list (read live with the service account via the
Google Drive API), except service accounts and anyone in the MAIL_EXCLUDE variable. Recipients are
Bcc'd so they don't see each other's addresses. If the Drive API can't be read, MAIL_TO (a
comma-separated repository variable) is used instead.

How it's sent: Gmail SMTP from the bot's own Gmail address, with an app password
(secrets MAIL_USERNAME and MAIL_APP_PASSWORD). Google service accounts have no mailbox, so they
can't send mail themselves outside a Google Workspace domain.

Each gameday is emailed at most once (logged in the bots' memory as emails_sent.json).

    python bot_mailer.py                 # tomorrow (US Eastern), if there are games
    python bot_mailer.py --date 2026-11-22 --dry-run   # build it, show recipients, don't send
"""
import argparse
import html
import json
import os
import smtplib
import ssl
from datetime import datetime, timedelta
from email.message import EmailMessage
from zoneinfo import ZoneInfo

import pandas as pd

import publisher as P
from config import MEMORY, OUTPUT, PROCESSED, SPREADSHEET_ID

ET = ZoneInfo("America/New_York")
SENT_FILE = MEMORY / "emails_sent.json"
SHEET_URL = f"https://docs.google.com/spreadsheets/d/{SPREADSHEET_ID}" if SPREADSHEET_ID else ""
RISK_COLOR = {"Green": "#1e7b34", "Yellow": "#9a6a00", "Red": "#b3261e"}


# ------------------------------------------------------------------ who and when
def tomorrow_et() -> str:
    return (datetime.now(ET) + timedelta(days=1)).strftime("%Y-%m-%d")


def games_on(date: str) -> pd.DataFrame:
    g = pd.read_csv(PROCESSED / "games.csv")
    return g[pd.to_datetime(g.kickoff).dt.strftime("%Y-%m-%d") == date]


def split(var: str) -> set:
    return {x.strip().lower() for x in os.environ.get(var, "").replace(";", ",").split(",") if x.strip()}


def recipients() -> tuple[list, str]:
    """(email addresses, where they came from)."""
    try:
        from google.auth.transport.requests import AuthorizedSession
        creds, _, _ = P.google_credentials(["https://www.googleapis.com/auth/drive.metadata.readonly"])
        r = AuthorizedSession(creds).get(
            f"https://www.googleapis.com/drive/v3/files/{SPREADSHEET_ID}/permissions",
            params={"fields": "permissions(emailAddress,type,deleted)", "supportsAllDrives": "true"}, timeout=30)
        if not r.ok:
            raise RuntimeError(f"Google said {r.status_code}: {r.text[:300]}")
        found = {p["emailAddress"].lower() for p in r.json().get("permissions", [])
                 if p.get("type") in ("user", "group") and p.get("emailAddress") and not p.get("deleted")}
        source = "the sheet's sharing list"
    except Exception as e:  # Drive API off, or no Google sign-in in this run
        found, source = split("MAIL_TO"), "the MAIL_TO variable"
        msg = (f"Could not read the sheet's sharing list ({e}). If this run has no Google sign-in, check the "
               "workflow's keyless sign-in step. Otherwise enable the Google Drive API for the bot's Google Cloud project "
               "(console.cloud.google.com, APIs & Services, Library, Google Drive API, Enable), "
               "or list addresses in the MAIL_TO repository variable.")
        print("Mailer:", msg)
        P.report_to_github("## Gameday email: sharing list not read\n\n" + msg)
    keep = sorted(a for a in found if not a.endswith(".gserviceaccount.com") and a not in split("MAIL_EXCLUDE"))
    return keep, source


def sent_log() -> dict:
    return json.loads(SENT_FILE.read_text()) if SENT_FILE.exists() else {}


# ------------------------------------------------------------------ the message
def fmt_time(hhmm: str) -> str:
    try:
        return datetime.strptime(hhmm, "%H:%M").strftime("%-I:%M %p ET")
    except ValueError:
        return hhmm


def fmt_money(v):
    return "" if v is None or v != v else f"${v:,.2f}"


def build(rows: list, date: str) -> tuple[str, str, str]:
    """(subject, plain text, html)."""
    day = datetime.strptime(date, "%Y-%m-%d").strftime("%A, %b %-d")
    df = pd.DataFrame(rows)
    sec = (lambda s: df[df.section == s] if len(df) else df)  # noqa: E731
    slips, picks, bets, games = sec("Slip"), sec("Pick"), sec("Best Bet"), sec("Game")
    subject = f"NFL best plays for {day}"
    e = html.escape

    text = [subject, "=" * len(subject), ""]
    parts = []
    if len(slips):
        text.append("PICKER SLIPS (simulated $100 banks)")
        cards = []
        for r in slips.itertuples():
            legs = r.play.split(": ", 1)[-1].split("; ")
            kind = r.play.split(":", 1)[0]
            text.append(f"- [{r.risk}] {kind}: stake {fmt_money(r.stake_usd)}, expected payout "
                        f"{fmt_money(r.expected_payout_usd)}, {r.chance_pct:.0f}% chance of profit")
            text += [f"    {leg}" for leg in legs]
            color = RISK_COLOR.get(r.risk, "#555")
            cards.append(
                f'<div style="border:1px solid #e3e6ea;border-left:4px solid {color};border-radius:8px;padding:12px 14px;margin:0 0 10px">'
                f'<div style="font-size:13px;color:{color};font-weight:600">{e(r.risk)} &middot; {e(kind)}</div>'
                f'<div style="font-size:14px;margin:4px 0 8px;color:#1b1f24">Stake <b>{fmt_money(r.stake_usd)}</b> &middot; '
                f'expected payout <b>{fmt_money(r.expected_payout_usd)}</b> &middot; {r.chance_pct:.0f}% chance of profit</div>'
                + "".join(f'<div style="font-size:13px;color:#3a4048;padding:2px 0">{e(leg)}</div>' for leg in legs)
                + f'<div style="font-size:12px;color:#6b7280;margin-top:6px">{e(r.note)}</div></div>')
        parts.append(("Picker slips", "".join(cards)))
        text.append("")
    if len(picks):
        text.append("TOP SUGGESTED PICKS")
        items = []
        for r in picks.itertuples():
            flag = " (Questionable)" if "Questionable" in (r.note or "") else ""
            text.append(f"- {r.play} ({r.chance_pct:.0f}%), {r.game}{flag}")
            items.append(f'<tr><td style="padding:6px 0;font-size:14px;color:#1b1f24">{e(r.play)}'
                         + (' <span style="color:#9a6a00;font-size:12px">Questionable</span>' if flag else "")
                         + f'<div style="font-size:12px;color:#6b7280">{e(r.game)} &middot; {e(r.note or "")}</div></td>'
                         f'<td style="padding:6px 0;font-size:14px;text-align:right;white-space:nowrap;color:#1e7b34"><b>{r.chance_pct:.0f}%</b></td></tr>')
        parts.append(("Top Suggested Picks", f'<table style="width:100%;border-collapse:collapse">{"".join(items)}</table>'))
        text.append("")
    if len(bets):
        text.append("POLYMARKET BEST BETS ($100 bank)")
        items = []
        for r in bets.itertuples():
            text.append(f"- {r.play}: stake {fmt_money(r.stake_usd)}, {r.chance_pct:.0f}% by the bot, {r.game}")
            items.append(f'<tr><td style="padding:6px 0;font-size:14px;color:#1b1f24">{e(r.play)}'
                         f'<div style="font-size:12px;color:#6b7280">{e(r.game)} &middot; {e(r.note or "")}</div></td>'
                         f'<td style="padding:6px 0;font-size:14px;text-align:right;white-space:nowrap">{fmt_money(r.stake_usd)}'
                         f'<div style="font-size:12px;color:#6b7280">{r.chance_pct:.0f}% chance</div></td></tr>')
        parts.append(("Polymarket Best Bets", f'<table style="width:100%;border-collapse:collapse">{"".join(items)}</table>'))
        text.append("")
    if len(games):
        text.append("GAMES")
        items = []
        for r in games.itertuples():
            text.append(f"- {fmt_time(r.kickoff_et)} {r.game}: {r.play.split(';')[0]} ({r.chance_pct:.0f}%)")
            items.append(f'<tr><td style="padding:4px 0;font-size:13px;color:#6b7280;white-space:nowrap">{e(fmt_time(r.kickoff_et))}</td>'
                         f'<td style="padding:4px 8px;font-size:13px;color:#1b1f24">{e(r.game)}</td>'
                         f'<td style="padding:4px 0;font-size:13px;color:#1b1f24">{e(r.play.split(";")[0])} ({r.chance_pct:.0f}%)</td></tr>')
        parts.append(("Games", f'<table style="width:100%;border-collapse:collapse">{"".join(items)}</table>'))
        text.append("")
    note = ("Check late injury news before locking anything in. Picks and stakes are the bots' simulated "
            "plays, not financial advice. Bet only what you can afford to lose, and only where it is legal for you.")
    why = "You're getting this because the NFL Spreadsheet is shared with you. Ask the sheet's owner to stop it."
    text += [note, SHEET_URL, "", why]

    body = "".join(f'<h2 style="font-size:15px;letter-spacing:.04em;text-transform:uppercase;color:#6b7280;margin:22px 0 10px">{e(t)}</h2>{h}'
                   for t, h in parts)
    page = (
        '<div style="background:#f4f6f8;padding:20px 12px;font-family:-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif">'
        '<div style="max-width:600px;margin:0 auto;background:#ffffff;border-radius:12px;overflow:hidden;border:1px solid #e3e6ea">'
        '<div style="background:#13294b;color:#ffffff;padding:18px 20px">'
        '<div style="font-size:12px;letter-spacing:.08em;text-transform:uppercase;opacity:.8">NFL Sheet Bot</div>'
        f'<div style="font-size:22px;font-weight:600;margin-top:4px">Best plays for {e(day)}</div>'
        f'<div style="font-size:13px;opacity:.85;margin-top:4px">{len(games)} game{"s" if len(games) != 1 else ""}</div></div>'
        f'<div style="padding:4px 20px 20px">{body}'
        f'<p style="font-size:12px;color:#6b7280;line-height:1.5;margin:20px 0 0">{e(note)}</p>'
        + (f'<p style="margin:14px 0 0"><a href="{SHEET_URL}" style="display:inline-block;background:#13294b;color:#ffffff;'
           f'text-decoration:none;padding:10px 16px;border-radius:8px;font-size:14px">Open the NFL Spreadsheet</a></p>' if SHEET_URL else "")
        + f'<p style="font-size:11px;color:#9aa1a9;margin:16px 0 0">{e(why)}</p></div></div></div>')
    return subject, "\n".join(text), page


def send(subject, text, page, to: list):
    user, pw = os.environ.get("MAIL_USERNAME", ""), os.environ.get("MAIL_APP_PASSWORD", "").replace(" ", "")
    msg = EmailMessage()
    msg["Subject"], msg["From"], msg["To"] = subject, f"NFL Sheet Bot <{user}>", user
    msg["Bcc"] = ", ".join(to)
    msg.set_content(text)
    msg.add_alternative(page, subtype="html")
    with smtplib.SMTP_SSL("smtp.gmail.com", 465, context=ssl.create_default_context(), timeout=60) as s:
        s.login(user, pw)
        s.send_message(msg)


def run(date: str, dry_run=False, force=False):
    from bot_preview import preview
    if games_on(date).empty:
        print(f"Mailer: no NFL games on {date}; nothing to send")
        return
    log = sent_log()
    if date in log and not force:
        print(f"Mailer: {date} already emailed at {log[date]['at']}; not sending again")
        return
    rows = preview(MEMORY, date)
    subject, text, page = build(rows, date)
    (OUTPUT / "gameday_email.html").write_text(page)
    to, source = recipients()
    print(f"Mailer: {subject}: {len(rows)} plays, {len(to)} recipients from {source}")
    if dry_run:
        print("Mailer: dry run, not sent. Recipients:", ", ".join(to))
        return
    if not (os.environ.get("MAIL_USERNAME") and os.environ.get("MAIL_APP_PASSWORD")):
        P.report_to_github("## Gameday email not sent\n\nAdd the repository secrets MAIL_USERNAME (the bot's Gmail "
                           "address) and MAIL_APP_PASSWORD (its app password) under Settings, Secrets and "
                           "variables, Actions.")
        print("Mailer: MAIL_USERNAME / MAIL_APP_PASSWORD not set; not sent")
        return
    if not to:
        print("Mailer: no recipients; not sent")
        return
    send(subject, text, page, to)
    log[date] = {"at": datetime.now(ET).strftime("%Y-%m-%d %H:%M ET"), "recipients": len(to), "plays": len(rows)}
    SENT_FILE.write_text(json.dumps(log, indent=1))
    print(f"Mailer: sent to {len(to)} people")
    P.report_to_github(f"## Gameday email sent\n\n{subject}: {len(rows)} plays to {len(to)} people (from {source}).")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default="")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true", help="send again even if this gameday was already emailed")
    a = ap.parse_args()
    run(a.date or tomorrow_et(), a.dry_run, a.force)
