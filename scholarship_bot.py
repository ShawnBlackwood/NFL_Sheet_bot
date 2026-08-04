import os
import json
import gspread
from google.oauth2.service_account import Credentials
from google import genai

# Setup Google Sheets API Access
SCOPES = ["https://www.googleapis.com/auth/spreadsheets"]

# Parse the secret JSON and fix escaped newline characters in the RSA key
raw_creds = os.environ.get("GOOGLE_CREDS_JSON", "{}")
creds_dict = json.loads(raw_creds)

if "private_key" in creds_dict:
    # Converts literal '\n' text strings back to actual multiline PEM format
    creds_dict["private_key"] = creds_dict["private_key"].replace("\\n", "\n")

credentials = Credentials.from_service_account_info(creds_dict, scopes=SCOPES)
gc = gspread.authorize(credentials)

# Open your Scholarship Tracking Database by Key
SPREADSHEET_ID = "1kw5zTiF0Fm2vVzqlCEyPM_f-fxRckfwE13sN_AjRcts"
sheet = gc.open_by_key(SPREADSHEET_ID).sheet1

# Initialize the new Google GenAI Client
client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

def fetch_and_append_new_opportunities():
    # Load existing sheet data to avoid duplicate entries
   all_rows = sheet.get_all_values()
    existing_names = [str(row[0]).strip().lower() for row in all_rows[1:] if row] if len(all_rows) > 1 else []
    
    prompt = """
    Identify 3 real, active scholarships for Texas college students meeting these strict parameters:
    1. Minimum Amount: >= $100
    2. Minimum Match Score: >= 30% for a First-Gen, Texas State Electrical Engineering student from La Grange/Fayette County with a 2.56 GPA, TRIO SSS, and Walmart associate background.
    3. Focus on Fayette, Hays, Travis, Bexar counties, or Texas statewide endowments.
    
    Return ONLY a raw JSON array of objects with keys:
    "NAME", "AMOUNT", "DUE DATE", "EFFORT TYPE", "REQUIREMENTS", "COMPLETION STATUS", "MATCH SCORE", "PAYOUT TYPE", "REGIONAL SOURCE", "LINK", "DUE DATE", "NOTES"
    """
    
    response = client.models.generate_content(
        model='gemini-2.5-flash',
        contents=prompt
    )
    
    try:
        raw_text = response.text.strip().replace("```json", "").replace("```", "")
        new_items = json.loads(raw_text)
        
        rows_to_append = []
        for item in new_items:
            name = item.get("NAME", "").strip()
            amount = float(item.get("AMOUNT", 0))
            match_score = int(str(item.get("MATCH SCORE", "0")).replace("%", ""))
            
            if name.lower() not in existing_names and amount >= 100 and match_score >= 30:
                row = [
                    item.get("NAME"),
                    item.get("AMOUNT"),
                    item.get("DUE DATE"),
                    item.get("EFFORT TYPE"),
                    item.get("REQUIREMENTS"),
                    "Not Started",
                    f"{match_score}%",
                    item.get("PAYOUT TYPE", "Bursar"),
                    item.get("REGIONAL SOURCE", "Texas"),
                    item.get("LINK"),
                    item.get("NOTES")
                ]
                rows_to_append.append(row)
                
        if rows_to_append:
            sheet.append_rows(rows_to_append)
            print(f"Successfully added {len(rows_to_append)} new autonomous entries!")
        else:
            print("No new unique opportunities found matching criteria.")
            
    except Exception as e:
        print(f"Error processing response: {e}\nRaw output: {response.text}")

if __name__ == "__main__":
    fetch_and_append_new_opportunities()
