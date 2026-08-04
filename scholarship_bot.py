import os
import json
import gspread
from google.oauth2.service_account import Credentials
import google.generativeai as genai

# Setup Google Sheets API Access
SCOPES = ["https://www.googleapis.com/auth/spreadsheets"]
# Service account JSON credentials stored as an environment variable or local file
creds_json = json.loads(os.environ.get("GOOGLE_CREDS_JSON"))
credentials = Credentials.from_service_account_info(creds_json, scopes=SCOPES)
gc = gspread.authorize(credentials)

# Open your Scholarship Tracking Database by ID
SPREADSHEET_ID = "1kw5zTiF0Fm2vVzqlCEyPM_f-fxRckfwE13sN_AjRcts"
sheet = gc.open_by_key(SPREADSHEET_ID).sheet1

# Configure Gemini API
genai.configure(api_key=os.environ.get("GEMINI_API_KEY"))
model = genai.GenerativeModel('gemini-1.5-flash')

def fetch_and_append_new_opportunities():
    # Load existing sheet data to avoid duplicate entries
    existing_records = sheet.get_all_records()
    existing_names = [str(r.get('NAME', '')).strip().lower() for r in existing_records]
    
    prompt = """
    Identify 3 real, active scholarships for Texas college students meeting these strict parameters:
    1. Minimum Amount: >= $100
    2. Minimum Match Score: >= 30% for a First-Gen, Texas State Electrical Engineering student from La Grange/Fayette County with a 2.56 GPA, TRIO SSS, and Walmart associate background.
    3. Focus on Fayette, Hays, Travis, Bexar counties, or Texas statewide endowments.
    
    Return ONLY a JSON list of objects with keys:
    "NAME", "AMOUNT", "DUE DATE", "EFFORT TYPE", "REQUIREMENTS", "COMPLETION STATUS", "MATCH SCORE", "PAYOUT TYPE", "REGIONAL SOURCE", "LINK", "NOTES"
    """
    
    response = model.generate_content(prompt)
    
    try:
        # Extract JSON from model output
        raw_text = response.text.strip().replace("```json", "").replace("```", "")
        new_items = json.loads(raw_text)
        
        rows_to_append = []
        for item in new_items:
            name = item.get("NAME", "").strip()
            # Duplicate check & minimum thresholds
            amount = float(item.get("AMOUNT", 0))
            match_score = int(str(item.get("MATCH SCORE", "0")).replace("%", ""))
            
            if name.lower() not in existing_names and amount >= 100 and match_score >= 30:
                row = [
                    item.get("NAME"),
                    item.get("AMOUNT"),
                    item.get("DUE DATE"),
                    item.get("EFFORT TYPE"),
                    item.get("REQUIREMENTS"),
                    "Not Started", # Default status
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
        print(f"Error processing response: {e}")

if __name__ == "__main__":
    fetch_and_append_new_opportunities()
