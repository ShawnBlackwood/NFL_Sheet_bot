"""Google Sheets plumbing shared by every sport (moved from nfl_predictor/publisher.py).

Keyless Workload Identity Federation when the workflow signed in, otherwise a service-account key.
"""
import json
import os
import re

import numpy as np
import pandas as pd

HEADER_FMT = {"textFormat": {"bold": True, "foregroundColor": {"red": 1, "green": 1, "blue": 1}},
              "backgroundColor": {"red": 0.0, "green": 0.2, "blue": 0.41}}
# Dates/times and win-loss records ("8-1") that Sheets would otherwise convert into date serial numbers.
ISO_DATE = re.compile(r"^(\d{4}-\d{2}-\d{2}([ T]\d{2}:\d{2}(:\d{2})?)?|\d{1,2}-\d{1,2}(-\d{1,2})?)$")


def grid(sheet_id, r0, r1, c0, c1):
    return {"sheetId": sheet_id, "startRowIndex": r0, "endRowIndex": r1, "startColumnIndex": c0, "endColumnIndex": c1}


def keyless_available() -> bool:
    """True when GitHub Actions has signed in to Google with Workload Identity Federation
    (google-github-actions/auth writes a short-lived credentials file; no key is stored)."""
    return bool(os.environ.get("GOOGLE_APPLICATION_CREDENTIALS"))


def google_credentials(scopes):
    """(credentials, service-account email, how it signs in): keyless when the workflow set it up."""
    if keyless_available():
        from google.auth import identity_pool
        info = json.loads(open(os.environ["GOOGLE_APPLICATION_CREDENTIALS"]).read())
        c = identity_pool.Credentials.from_info(info, scopes=scopes)  # signs in on first use, not here
        email = os.environ.get("GCP_SERVICE_ACCOUNT", "the service account in the workflow")
        how = "keyless (Workload Identity Federation)"
    else:
        from google.oauth2.service_account import Credentials
        creds = json.loads(os.environ.get("GOOGLE_CREDS_JSON", "") or "{}")
        if "private_key" in creds:
            creds["private_key"] = creds["private_key"].replace("\\n", "\n")
        email = creds.get("client_email", "(no client_email in GOOGLE_CREDS_JSON)")
        c = Credentials.from_service_account_info(creds, scopes=scopes)
        how = "service-account key (GOOGLE_CREDS_JSON)"
    return c, email, how


def sheets_configured(spreadsheet_id: str) -> bool:
    return bool(spreadsheet_id) and (keyless_available() or bool(os.environ.get("GOOGLE_CREDS_JSON")))


def open_sheet(spreadsheet_id: str):
    """The gspread Spreadsheet, with automatic back-off when Google says 'too many requests'."""
    import gspread
    c, email, how = google_credentials(["https://www.googleapis.com/auth/spreadsheets"])
    print(f"Sheets: writing as {email} via {how}")
    return gspread.authorize(c, http_client=gspread.BackOffHTTPClient).open_by_key(spreadsheet_id)


def read_tab(sh, name) -> pd.DataFrame:
    try:
        values = sh.worksheet(name).get_all_values()
    except Exception:
        return pd.DataFrame()
    return pd.DataFrame(values[1:], columns=values[0]) if values else pd.DataFrame()


def clean(df) -> list[list]:
    """Plain Python values (no NaN / numpy types) so the Sheets API accepts them."""
    def cell(v):
        if v is None or v is pd.NA or (isinstance(v, float) and not np.isfinite(v)):
            return ""
        if isinstance(v, str) and ISO_DATE.match(v):
            return "'" + v  # keep dates and times as text: Sheets would otherwise turn them into serial numbers
        return v.item() if isinstance(v, np.generic) else v
    return [[cell(v) for v in row] for row in df.astype(object).values.tolist()]


# Tabs that were renamed: the old tab is renamed in place (same tab id, so links to it keep working) instead of left behind.
RENAMED = {"Upset Watch": "Sink or Swim Upsets", "Player Watch": "Sink or Swim Players"}


def write_tabs(sh, tabs: dict):
    """Write DataFrames to a Google Sheet, one tab each (created if missing), with the shared styling. Values are replaced in a few
    batched calls; nothing else in the sheet is touched."""
    from core import styling as S
    existing = {ws.title: ws for ws in sh.worksheets()}
    moves = [{"updateSheetProperties": {"properties": {"sheetId": existing[old].id, "title": new}, "fields": "title"}}
             for old, new in RENAMED.items() if old in existing and new not in existing and new in tabs]
    if moves:
        sh.batch_update({"requests": moves})
        existing = {ws.title: ws for ws in sh.worksheets()}
    new = [n for n in tabs if n not in existing]
    if new:
        sh.batch_update({"requests": [{"addSheet": {"properties": {"title": n}}} for n in new]})
        existing = {ws.title: ws for ws in sh.worksheets()}
    sh.values_batch_clear(body={"ranges": [f"'{n}'" for n in tabs]})
    req = []
    for name, df in tabs.items():
        ws = existing[name]
        rows, cols = len(df) + 1, max(len(df.columns), 1)
        req += [{"updateSheetProperties": {"properties": {"sheetId": ws.id, "gridProperties": {
                    "rowCount": max(rows + 1, 50), "columnCount": max(cols, 10), "frozenRowCount": 1}},
                    "fields": "gridProperties.rowCount,gridProperties.columnCount,gridProperties.frozenRowCount"}},
                {"repeatCell": {"range": grid(ws.id, 0, 1, 0, cols), "cell": {"userEnteredFormat": HEADER_FMT},
                                "fields": "userEnteredFormat.textFormat,userEnteredFormat.backgroundColor"}},
                {"repeatCell": {"range": grid(ws.id, 1, max(rows + 1, 50), 0, max(cols, 10)),
                                "cell": {"userEnteredFormat": {}}, "fields": "userEnteredFormat.numberFormat"}}]
    sh.batch_update({"requests": req})
    sh.values_batch_update(body={"valueInputOption": "USER_ENTERED", "data": [
        {"range": f"'{n}'!A1", "values": [list(df.columns)] + clean(S.blank_repeats(n, df))} for n, df in tabs.items()]})
    meta = S.sheet_metadata(sh)
    style = []
    for name, df in tabs.items():
        sid = existing[name].id
        style += S.style_requests(sid, name, df, meta.get(sid))
    try:
        sh.batch_update({"requests": style})
    except Exception as e:  # styling must never stop the data from being saved
        print(f"WARNING: sheet styling failed: {e}")
