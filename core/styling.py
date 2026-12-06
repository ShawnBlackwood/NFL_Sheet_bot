"""Sheet styling shared by every sport's publisher and Picker: one consistent, readable look.

Re-applied on every run (the bot rewrites its tabs each time), so formatting never drifts:
  * tab colours by area, no gridlines, frozen header row and key left-hand columns
  * a dark header with white bold wrapped text and hover notes explaining the less obvious columns
  * column widths sized to the content, long text wrapped, short codes centred
  * number formats from the column name: 77.6 -> 77.6%, 13 -> 13.0¢, 4.5 -> $4.50
  * alternating row shading, and colour cues: HIT / MISS, OVER / UNDER, injury status,
    risk grades, and green colour scales on lean / edge / win % columns
Tabs the user types into (Prop Checker, Lines Inbox) only get the look; their values,
input colours and rules are never touched.
"""
import re

import numpy as np
import pandas as pd


def rgb(r, g, b):
    return {"red": r, "green": g, "blue": b}


NAVY = rgb(0.07, 0.16, 0.29)
WHITE = rgb(1, 1, 1)
BAND = rgb(0.95, 0.96, 0.98)
GREEN_BG, GREEN_TX = rgb(0.85, 0.94, 0.86), rgb(0.07, 0.42, 0.18)
RED_BG, RED_TX = rgb(0.98, 0.86, 0.86), rgb(0.66, 0.1, 0.1)
AMBER_BG, AMBER_TX = rgb(1.0, 0.94, 0.78), rgb(0.6, 0.38, 0.0)
GREY_TX = rgb(0.5, 0.5, 0.5)
SCALE_LOW, SCALE_HIGH = rgb(1, 1, 1), rgb(0.55, 0.82, 0.6)

# Common tab conventions; each sport adds its own tabs with configure().
TAB_COLORS = {
    "Overview": NAVY,
    **{t: rgb(0.2, 0.62, 0.33) for t in ("Picker Slips", "Picker Account", "Lines Inbox", "Picker Legs")},
    "Best Bets": rgb(0.16, 0.45, 0.82),
}
# Tabs with a filter on the header row (the funnel on each column: sort, or show only one app / stat / team). A filter the
# user picked survives each rewrite; only its range is moved to fit the new rows.
FILTER_TABS = {"App Lines", "Props vs Polymarket", "Player Projections", "Likely Overs", "Suggested Picks"}
FROZEN_COLS = {"Picker Slips": 2, "Picker Legs": 1, "Learning": 2, "Picker Account": 2, "Best Bets": 2, "Overview": 1}


def configure(tab_colors=None, frozen_cols=None, notes=None):
    """Add a sport's tab colours, frozen columns and header notes to the shared defaults."""
    TAB_COLORS.update(tab_colors or {})
    FROZEN_COLS.update(frozen_cols or {})
    NOTES.update(notes or {})


NOTES = {
    "Lean %": "The model's chance this pick hits.",
    "Risk": "Green: 45%+ chance the slip makes a profit. Yellow: 25-45%. Red: under 25%.",
    "Chance of Profit %": "Chance the slip pays back more than the stake.",
    "Chance All Hit %": "Chance every pick on the slip hits.",
    "Expected Return per $1": "Average payout per $1 staked on PrizePicks. Above 1.00 = profitable on average.",
    "Underdog Return per $1": "Average payout per $1 staked on Underdog. Above 1.00 = profitable on average.",
    "Total Stake $": "Money taken from the three banks for this slip (PrizePicks + Underdog + Polymarket).",
    "PrizePicks Stake $": "Bank money on this slip: Green 5%, Yellow 3%, Red 1.5% of the balance x the risk factor, x 1 - 2 by the bot's confidence in the slip, in 25-cent steps, never under $1.",
    "PrizePicks Expected Payout $": "Stake x expected return: what the slip pays back on average.",
    "PrizePicks Max Payout $": "Payout if every pick hits.",
    "Underdog Expected Payout $": "Stake x expected return on Underdog.",
    "Polymarket Max Payout $": "Each contract pays $1 if its pick hits; this is the total if all of them hit.",
    "Stake Note": "Planned = sized now, placed within 24 hours of kickoff. Skips are explained here.",
    "Polymarket Legs Available": "How many of the slip's picks have a Polymarket market to buy.",
    "Lines": "'Your board' = lines you pasted in Lines Inbox. 'Reference lines' = the bot's own lines (practice).",
    "Edge (pts)": "Fair % minus the price to buy, in percentage points, before fees.",
    "Fair %": "The model's fair probability for this bet.",
    "Price ¢": "Polymarket price to buy (cents per $1 payout).",
    "Stake (% bankroll)": "Suggested bet size (quarter-Kelly), capped for safety.",
    "Fair Win %": "Win chance for the picked team: Vegas line blended with the stats model.",
    "Vegas No-Vig %": "Vegas moneyline win chance with the bookmaker's margin removed.",
    "Fair Spread (home)": "Negative = home team favoured by that many points.",
    "Line Source": "Where the line came from: a Polymarket market, or the player's median over his last 6 games.",
    "Market Over %": "Polymarket's price for the over at this line.",
    "Floor (p10)": "Fantasy score he beats 90% of the time.",
    "Ceiling (p90)": "Fantasy score he beats only 10% of the time.",
    "Anytime TD %": "Chance he scores a rushing or receiving touchdown.",
    "Opp vs League Avg": "Fantasy points this defence allows vs the league average for his position (1.1 = 10% more).",
    "Team Vacated Targets %": "Share of team targets from injured or departed players that must go somewhere.",
    "Clears Flex Break-even": "YES if the chance beats the 6-pick Flex break-even per pick.",
    "Section": "Picker slip, Suggested Pick, Polymarket Best Bet or Game pick.",
    "Stake $": "Bank money on this play (simulated $100 banks), never under $1.",
    "Expected Payout $": "Stake x expected return: what the play pays back on average, not a likely result.",
    "Chance %": "The bot's chance this play wins (for a slip: chance it makes a profit).",
    "Result": "HIT / MISS from the final box score. VOID = did not play; withdrawn = dropped before kickoff.",
}
RESULT_COLS = {"Result", "result", "pick_correct"}
PICK_COLS = {"Pick", "pick", "Lean", "lean"}
SCALES = {"Lean %": (50, 85), "Fair Win %": (50, 90), "Chance %": (50, 85), "Edge (pts)": (0, 10),
          "Chance of Profit %": (20, 60), "Expected Return per $1": (1, 3), "Underdog Return per $1": (1, 3),
          "Underdog Chance of Profit %": (20, 60), "lean_pct": (50, 85)}
STATUS_COLS = {"Status"}  # injury status (Injuries, Player Projections)
WRAP_MIN_CHARS = 48


GROUPED_TABS = {"Learning", "Model Accuracy", "Picker Account"}


def blank_repeats(name, df):
    """Show each section name once, at the top of its block (for tabs grouped by their first column)."""
    if name not in GROUPED_TABS or not len(df):
        return df
    first = df.iloc[:, 0]
    out = df.copy()
    out.iloc[:, 0] = first.where(first != first.shift(), "")
    return out


def grid(sheet_id, r0, r1, c0, c1):
    return {"sheetId": sheet_id, "startRowIndex": r0, "endRowIndex": r1, "startColumnIndex": c0, "endColumnIndex": c1}


def number_format(name, values):
    if not pd.api.types.is_numeric_dtype(values):
        return None
    if name.endswith("¢"):
        return '0.0"¢"'
    if name.startswith("Liquidity"):
        return '"$"#,##0'
    if name.endswith("$"):
        return '"$"#,##0.00;[Red]-"$"#,##0.00'
    if "%" in re.sub(r"\(.*?\)", "", name):  # "Confident Picks (58%+)" is a count, not a percentage
        return '0.0"%"'
    if "per $1" in name:
        return '0.00"x"'
    v = pd.to_numeric(values, errors="coerce").dropna()
    if len(v) and (v == v.round()).all():  # whole numbers: plain counts (also clears a stale format left on the column)
        return '0'
    return None


def width_px(name, values, user_tab, tab=""):
    if tab == "Overview":
        return 720 if name == "Detail" else 250  # a comfortable reading width for the explanations
    head = max(len(w) for w in str(name).split()) if str(name).strip() else 4
    chars = max(head, min(len(str(name)), 10))
    if not user_tab and len(values):
        text = values.dropna().astype(str)
        text = text[~text.str.startswith("=")]
        lens = text.map(lambda v: max(len(line) for line in v.split("\n")) if v else 0)
        if len(lens):
            chars = max(chars, float(np.percentile(lens, 90)))
    return int(min(max(7.2 * chars + 22, 56), 420))


def cond(sheet_id, n_rows, c, condition_type, values, fmt, c1=None):
    return {"addConditionalFormatRule": {"index": 0, "rule": {
        "ranges": [grid(sheet_id, 1, max(n_rows, 2), c, c1 if c1 is not None else c + 1)],
        "booleanRule": {"condition": {"type": condition_type, "values": [{"userEnteredValue": v} for v in values]},
                        "format": fmt}}}}


def style_requests(sheet_id, name, df, sheet_meta=None, *, user_tab=False, table=False, keep_rules=False):
    """All formatting requests for one tab. sheet_meta is the tab's entry from spreadsheet metadata
    (bandedRanges, conditionalFormats) so the old banding and colour rules can be replaced."""
    meta = sheet_meta or {}
    cols = list(df.columns)
    n_cols, n_rows = max(len(cols), 1), len(df) + 1
    end_row = max(n_rows, 2)
    req = []
    if not table:
        req += [{"deleteBanding": {"bandedRangeId": b["bandedRangeId"]}} for b in meta.get("bandedRanges", [])]
    if not (user_tab or keep_rules):
        req += [{"deleteConditionalFormatRule": {"sheetId": sheet_id, "index": 0}}
                for _ in meta.get("conditionalFormats", [])]

    props = {"sheetId": sheet_id, "gridProperties": {"hideGridlines": True, "frozenRowCount": 1,
                                                     "frozenColumnCount": min(FROZEN_COLS.get(name, 0), n_cols)}}
    fields = "gridProperties.hideGridlines,gridProperties.frozenRowCount,gridProperties.frozenColumnCount"
    if name in TAB_COLORS:
        props["tabColorStyle"] = {"rgbColor": TAB_COLORS[name]}
        fields += ",tabColorStyle"
    req.append({"updateSheetProperties": {"properties": props, "fields": fields}})
    if name in FILTER_TABS and not table and len(df):
        keep = (meta.get("basicFilter") or {}).get("filterSpecs") or []
        keep = [f for f in keep if f.get("columnIndex", n_cols) < n_cols]  # a column the new tab no longer has is dropped
        req.append({"setBasicFilter": {"filter": {"range": grid(sheet_id, 0, n_rows, 0, n_cols),
                                                  **({"filterSpecs": keep} if keep else {})}}})

    # Header: dark band, white bold wrapped text, a taller row; hover notes on the less obvious columns.
    if not table:
        req.append({"repeatCell": {"range": grid(sheet_id, 0, 1, 0, n_cols), "cell": {"userEnteredFormat": {
            "backgroundColor": NAVY, "horizontalAlignment": "CENTER", "verticalAlignment": "MIDDLE",
            "wrapStrategy": "WRAP", "textFormat": {"bold": True, "fontSize": 10, "foregroundColor": WHITE}}},
            "fields": "userEnteredFormat(backgroundColor,horizontalAlignment,verticalAlignment,wrapStrategy,textFormat)"}})
    else:
        req.append({"repeatCell": {"range": grid(sheet_id, 0, 1, 0, n_cols), "cell": {"userEnteredFormat": {
            "verticalAlignment": "MIDDLE", "wrapStrategy": "WRAP", "horizontalAlignment": "CENTER"}},
            "fields": "userEnteredFormat(verticalAlignment,wrapStrategy,horizontalAlignment)"}})
    req.append({"updateDimensionProperties": {"range": {"sheetId": sheet_id, "dimension": "ROWS", "startIndex": 0,
                                                        "endIndex": 1}, "properties": {"pixelSize": 54},
                                              "fields": "pixelSize"}})
    for i, c in enumerate(cols):
        if c in NOTES:
            req.append({"repeatCell": {"range": grid(sheet_id, 0, 1, i, i + 1), "cell": {"note": NOTES[c]},
                                       "fields": "note"}})

    # Body: middle-aligned, readable widths; long text wraps, short codes are centred.
    if not user_tab:
        req.append({"repeatCell": {"range": grid(sheet_id, 1, end_row, 0, n_cols), "cell": {"userEnteredFormat": {
            "verticalAlignment": "MIDDLE", "wrapStrategy": "CLIP", "textFormat": {"fontSize": 10}}},
            "fields": "userEnteredFormat(verticalAlignment,wrapStrategy,textFormat.fontSize)"}})
    for i, c in enumerate(cols):
        values = df[c]
        w = width_px(c, values, user_tab, name)
        req.append({"updateDimensionProperties": {"range": {"sheetId": sheet_id, "dimension": "COLUMNS",
                                                            "startIndex": i, "endIndex": i + 1},
                                                  "properties": {"pixelSize": w}, "fields": "pixelSize"}})
        if user_tab:
            continue
        text = values.dropna().astype(str)
        fmt, f = {}, []
        if len(text) and text.str.len().max() > WRAP_MIN_CHARS and not pd.api.types.is_numeric_dtype(values):
            fmt["wrapStrategy"], fmt["verticalAlignment"] = "WRAP", "TOP" if name == "Overview" else "MIDDLE"
            f += ["wrapStrategy", "verticalAlignment"]
        elif len(text) and text.str.len().max() <= 5 and not pd.api.types.is_numeric_dtype(values):
            fmt["horizontalAlignment"] = "CENTER"
            f.append("horizontalAlignment")
        nf = number_format(c, values)
        if nf:
            fmt["numberFormat"] = {"type": "NUMBER", "pattern": nf}
            f.append("numberFormat")
        if i == 0 and name in ("Overview", "Learning", "Picker Account", "Model Accuracy"):
            fmt["textFormat"] = {"bold": True, "fontSize": 10, "foregroundColor": NAVY}
            f.append("textFormat")
        if f:
            req.append({"repeatCell": {"range": grid(sheet_id, 1, end_row, i, i + 1),
                                       "cell": {"userEnteredFormat": fmt},
                                       "fields": "userEnteredFormat(" + ",".join(f) + ")"}})

    if not table and not user_tab and len(df):
        req.append({"addBanding": {"bandedRange": {"range": grid(sheet_id, 0, n_rows, 0, n_cols), "rowProperties": {
            "headerColor": NAVY, "firstBandColor": WHITE, "secondBandColor": BAND}}}})
    if user_tab or keep_rules:
        return req
    return req + colour_rules(sheet_id, name, df)


def colour_rules(sheet_id, name, df):
    cols, n_rows = list(df.columns), len(df) + 1
    req = []
    for i, c in enumerate(cols):
        if c in RESULT_COLS:
            for words, bg, tx in ((("HIT", "TRUE", "Yes"), GREEN_BG, GREEN_TX), (("MISS", "FALSE", "No"), RED_BG, RED_TX),
                                  (("pending",), AMBER_BG, AMBER_TX)):
                for w in words:
                    req.append(cond(sheet_id, n_rows, i, "TEXT_EQ", [w],
                                    {"backgroundColor": bg, "textFormat": {"bold": True, "foregroundColor": tx}}))
            for w in ("PUSH", "VOID", "withdrawn"):
                req.append(cond(sheet_id, n_rows, i, "TEXT_EQ", [w], {"textFormat": {"foregroundColor": GREY_TX}}))
        if c in PICK_COLS:
            req.append(cond(sheet_id, n_rows, i, "TEXT_STARTS_WITH", ["OVER"],
                            {"textFormat": {"bold": True, "foregroundColor": GREEN_TX}}))
            req.append(cond(sheet_id, n_rows, i, "TEXT_STARTS_WITH", ["UNDER"],
                            {"textFormat": {"bold": True, "foregroundColor": rgb(0.13, 0.33, 0.7)}}))
        if c in STATUS_COLS and name in ("Injuries", "Player Projections"):
            for w, bg, tx in (("Out", RED_BG, RED_TX), ("IR", RED_BG, RED_TX), ("Doubtful", AMBER_BG, AMBER_TX),
                              ("Questionable", rgb(1, 0.98, 0.85), AMBER_TX)):
                req.append(cond(sheet_id, n_rows, i, "TEXT_CONTAINS", [w],
                                {"backgroundColor": bg, "textFormat": {"foregroundColor": tx}}))
        if c == "Clears Flex Break-even":
            req.append(cond(sheet_id, n_rows, i, "TEXT_EQ", ["YES"],
                            {"backgroundColor": GREEN_BG, "textFormat": {"bold": True, "foregroundColor": GREEN_TX}}))
        if c in SCALES and pd.api.types.is_numeric_dtype(df[c]):
            lo, hi = SCALES[c]
            req.append({"addConditionalFormatRule": {"index": 0, "rule": {
                "ranges": [grid(sheet_id, 1, max(n_rows, 2), i, i + 1)],
                "gradientRule": {"minpoint": {"color": SCALE_LOW, "type": "NUMBER", "value": str(lo)},
                                 "maxpoint": {"color": SCALE_HIGH, "type": "NUMBER", "value": str(hi)}}}}})
    if "Risk" in cols and name != "Picker Slips":
        i = cols.index("Risk")
        for w, bg, tx in (("Green", GREEN_BG, GREEN_TX), ("Yellow", AMBER_BG, AMBER_TX), ("Red", RED_BG, RED_TX)):
            req.append(cond(sheet_id, n_rows, i, "TEXT_EQ", [w],
                            {"backgroundColor": bg, "textFormat": {"bold": True, "foregroundColor": tx}}))
    if name == "Best Bets" and "Section" in cols:
        # A coloured band per section, so slips, picks, bets and games read as groups.
        i = cols.index("Section")
        for w, color in (("Picker slip", rgb(0.2, 0.62, 0.33)), ("Suggested Pick", rgb(0.16, 0.45, 0.82)),
                         ("Polymarket Best Bet", rgb(0.45, 0.3, 0.75)), ("Game pick", rgb(0.93, 0.55, 0.13))):
            req.append(cond(sheet_id, n_rows, i, "TEXT_EQ", [w], {"textFormat": {"bold": True, "foregroundColor": color}}))
    if name == "Picker Account":
        # Profit in green, losses in red; risk rows and section labels stand out.
        req.append(cond(sheet_id, n_rows, 2, "CUSTOM_FORMULA", ['=AND(ISNUMBER(C2),C2<0)'],
                        {"textFormat": {"foregroundColor": RED_TX, "bold": True}}, c1=len(cols) - 1))
        req.append(cond(sheet_id, n_rows, 2, "CUSTOM_FORMULA", ['=AND(ISNUMBER(C2),C2>0,$B2="Net profit / loss $")'],
                        {"textFormat": {"foregroundColor": GREEN_TX, "bold": True}}, c1=len(cols) - 1))
        for w, bg in (("Green", GREEN_BG), ("Yellow", AMBER_BG), ("Red", RED_BG)):
            req.append(cond(sheet_id, n_rows, 1, "TEXT_STARTS_WITH", [w + ":"], {"backgroundColor": bg}))
        # Money rows as dollars, ROI as a percentage (the other rows are counts).
        for r, (section, item) in enumerate(zip(df.iloc[:, 0], df.iloc[:, 1]), start=1):
            pattern = ('"$"#,##0.00;[Red]-"$"#,##0.00' if str(item).endswith("$") or section == "Ledger"
                       else "0.0%" if str(item).startswith("ROI") else None)
            if pattern:
                req.append({"repeatCell": {"range": grid(sheet_id, r, r + 1, 2, len(cols) - 1), "cell": {
                    "userEnteredFormat": {"numberFormat": {"type": "NUMBER", "pattern": pattern}}},
                    "fields": "userEnteredFormat.numberFormat"}})
    if name == "Overview":
        req.append(cond(sheet_id, n_rows, 0, "CUSTOM_FORMULA", ['=$A2="Important"'],
                        {"backgroundColor": AMBER_BG, "textFormat": {"bold": True, "foregroundColor": AMBER_TX}}, c1=2))
    return req


def sheet_metadata(sh) -> dict:
    """{sheetId: {bandedRanges, conditionalFormats, tables}} for every tab, in one API call."""
    meta = sh.fetch_sheet_metadata({"fields": "sheets(properties.sheetId,bandedRanges.bandedRangeId,"
                                              "conditionalFormats.booleanRule.condition.type,tables.tableId,basicFilter.filterSpecs)"})
    return {s["properties"]["sheetId"]: s for s in meta.get("sheets", [])}
