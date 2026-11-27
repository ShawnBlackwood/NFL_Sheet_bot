import os
import json
import gspread
from google import genai

# Setup Google Sheets API Access
SCOPES = ["https://www.googleapis.com/auth/spreadsheets"]


def google_credentials(scopes):
    """Keyless sign-in (Workload Identity Federation) when the workflow set it up, the same way the sports sheets
    sign in; otherwise the service-account key in GOOGLE_CREDS_JSON."""
    if os.environ.get("GOOGLE_APPLICATION_CREDENTIALS"):
        from google.auth import identity_pool
        info = json.loads(open(os.environ["GOOGLE_APPLICATION_CREDENTIALS"]).read())
        return identity_pool.Credentials.from_info(info, scopes=scopes), "keyless (Workload Identity Federation)"
    from google.oauth2.service_account import Credentials
    creds_dict = json.loads(os.environ.get("GOOGLE_CREDS_JSON", "") or "{}")
    if "private_key" in creds_dict:
        # Converts literal '\\n' text strings back to actual multiline PEM format
        creds_dict["private_key"] = creds_dict["private_key"].replace("\\n", "\n")
    return Credentials.from_service_account_info(creds_dict, scopes=scopes), "service-account key (GOOGLE_CREDS_JSON)"


credentials, how = google_credentials(SCOPES)
print(f"Sheets: signing in via {how}")
gc = gspread.authorize(credentials)

# Open your Scholarship Tracking Database by Key
SPREADSHEET_ID = "1kw5zTiF0Fm2vVzqlCEyPM_f-fxRckfwE13sN_AjRcts"
sheet = gc.open_by_key(SPREADSHEET_ID).sheet1

# Initialize the new Google GenAI Client
client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))


def fetch_and_append_new_opportunities():
    """Fetch candidate scholarships from the model and append any new matching rows to the sheet.

    Improvements:
    - Fixed indentation
    - Robust parsing of AMOUNT and MATCH SCORE (handles $, commas, and %)
    - Safer sheet access with try/except
    - Removed duplicate "DUE DATE" key in the prompt
    """

    # Load existing sheet data to avoid duplicate entries
    try:
        all_rows = sheet.get_all_values()
    except Exception as e:
        print(f"Failed to read sheet data: {e}")
        return

    existing_names = [str(row[0]).strip().lower() for row in all_rows[1:] if row] if len(all_rows) > 1 else []

    prompt = """
    Identify 3 real, active scholarships for Texas college students meeting these strict parameters:
    1. Minimum Amount: >= $100
    2. Minimum Match Score: >= 30% for a First-Gen, Texas State Electrical Engineering student from La Grange/Fayette County with a 2.56 GPA, TRIO SSS, and Walmart associate background.
    3. Focus on Fayette, Hays, Travis, Bexar counties, or Texas statewide endowments.

    Return ONLY a raw JSON array of objects with keys:
    "NAME", "AMOUNT", "DUE DATE", "EFFORT TYPE", "REQUIREMENTS", "COMPLETION STATUS", "MATCH SCORE", "PAYOUT TYPE", "REGIONAL SOURCE", "LINK", "NOTES"
    """

    response = client.models.generate_content(
        model='gemini-2.5-flash',
        contents=prompt
    )

    try:
        raw_text = getattr(response, "text", "").strip().replace("```json", "").replace("```", "")
        new_items = json.loads(raw_text)

        rows_to_append = []
        for item in new_items:
            name = item.get("NAME", "").strip()

            # Robust amount parsing: strip $, commas, and whitespace
            amt_raw = str(item.get("AMOUNT", "0")).replace("$", "").replace(",", "").strip()
            try:
                amount = float(amt_raw) if amt_raw else 0.0
            except ValueError:
                amount = 0.0

            # Robust match score parsing: strip % and whitespace
            ms_raw = str(item.get("MATCH SCORE", "0")).replace("%", "").strip()
            try:
                match_score = int(float(ms_raw)) if ms_raw else 0
            except ValueError:
                match_score = 0

            # Basic validation/filtering
            if not name:
                continue

            if name.lower() not in existing_names and amount >= 100 and match_score >= 30:
                row = [
                    item.get("NAME"),
                    item.get("AMOUNT"),
                    item.get("DUE DATE"),
                    item.get("EFFORT TYPE"),
                    item.get("REQUIREMENTS"),
                    item.get("COMPLETION STATUS", "Not Started"),
                    f"{match_score}%",
                    item.get("PAYOUT TYPE", "Bursar"),
                    item.get("REGIONAL SOURCE", "Texas"),
                    item.get("LINK"),
                    item.get("NOTES"),
                ]
                rows_to_append.append(row)

        if rows_to_append:
            try:
                sheet.append_rows(rows_to_append)
                print(f"Successfully added {len(rows_to_append)} new autonomous entries!")
            except Exception as e:
                print(f"Failed to append rows: {e}")
        else:
            print("No new unique opportunities found matching criteria.")

    except json.JSONDecodeError as e:
        print(f"JSON decode error processing response: {e}\nRaw output: {getattr(response, 'text', '')}")
    except Exception as e:
        print(f"Error processing response: {e}\nRaw output: {getattr(response, 'text', '')}")


if __name__ == "__main__":
    fetch_and_append_new_opportunities()
