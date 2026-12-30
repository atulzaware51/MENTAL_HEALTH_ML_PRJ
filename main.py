# ==============================================================================
# STEP 1: IMPORTS
# ==============================================================================
import joblib                           # Loads the pre-trained ML model (.pkl file) from disk
import pandas as pd                     # Builds a DataFrame (table row) in the exact format the model expects
from fastapi import FastAPI             # Main framework used to create the web API
from pydantic import BaseModel, Field   # Validates incoming JSON data & enforces rules (min/max values)
from typing import Literal              # Restricts string fields to a fixed list of allowed choices
from fastapi.middleware.cors import CORSMiddleware  # Allows frontend apps (e.g., React) on other ports/domains to call this API
# what cors shares and talks with the frontend and backend
# how backend talkto  frontend due to cors because cors is a security feature that blocks
#  requests from different origins (domains, ports, or protocols) unless explicitly allowed. By configuring CORS middleware in the FastAPI application, we can specify which origins are permitted to access the API, enabling seamless communication between the frontend and backend while maintaining security.

# ==============================================================================
# STEP 2: ONE-TIME STARTUP (Runs once when the server starts, NOT per request)
# ==============================================================================
# Load the saved ML model into memory once so predictions are fast
model = joblib.load('Mental_Health_Model.pkl')

# List of known/frequent countries; anything not in this list gets mapped to 'Other'
top_countries = ['Other', 'India', 'USA', 'Canada', 'Australia', 'UK', 'Germany', 'Mexico', 'Turkey', 'France']

# Initialize the FastAPI application
app = FastAPI()

# Configure CORS middleware so browsers don't block requests from your frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],    # Allow requests from any website/origin (change to your domain in production)
    allow_methods=["*"],    # Allow all HTTP methods (GET, POST, etc.)
    allow_headers=["*"],    # Allow all HTTP headers (e.g., Content-Type, Authorization)
)


# ==============================================================================
# STEP 3: INPUT SCHEMA (Validates the JSON sent BY the user/frontend)
# ==============================================================================
# Pydantic automatically checks every field before `predict()` even runs.
# If any field is missing, the wrong type, or out of range, FastAPI returns a 422 error.
class StudentData(BaseModel):
    # `...` means the field is required; `ge` = greater than or equal to; `le` = less than or equal to
    age                     : int = Field(..., ge=10, le=100)
    gender                  : Literal['Male', 'Female']  # Only these exact strings are allowed
    country                 : str                        # Any string is accepted
    academic_level          : Literal['Undergraduate', 'Graduate', 'High School']
    most_used_platform      : Literal['Facebook', 'LinkedIn', 'Instagram', 'Snapchat', 'Twitter', 'YouTube', 'TikTok', 'LINE', 'KakaoTalk', 'VKontakte', 'WhatsApp', 'WeChat']
    purpose_of_use          : Literal['Networking', 'Education', 'Entertainment', 'News']
    avg_daily_usage_hours   : float = Field(..., ge=0, le=24)  # Decimal number between 0 and 24
    daily_unlocks           : int   = Field(..., ge=0)         # Non-negative whole number
    study_hours             : float = Field(..., ge=0, le=24)
    physical_activity_hours : float = Field(..., ge=0, le=24)
    sleep_hours_per_night   : float = Field(..., ge=0, le=24)
    stress_level            : Literal['Medium', 'Low', 'Very High', 'High']


# ==============================================================================
# STEP 4: OUTPUT SCHEMA (Defines the JSON shape sent BACK to the user)
# ==============================================================================
class PredictionResponse(BaseModel):
    predicted_mental_health_score: float  # Ensures the response always contains a float under this key


# ==============================================================================
# STEP 5: API ENDPOINTS (Routes)
# ==============================================================================
# Health-check / welcome route (GET http://127.0.0.1:8000/)
@app.get('/')
def greet():
    return {'Welcome Guys'}


# Prediction route (POST http://127.0.0.1:8000/predict)
# `response_model=PredictionResponse` guarantees the returned JSON matches our output schema
@app.post('/predict', response_model=PredictionResponse)
def predict(data: StudentData):
    # --- Flow Step A: Feature engineering ---
    # Group rare/unseen countries into "Other" to match how the model was trained
    country_group = data.country if data.country in top_countries else "Other"

    # --- Flow Step B: Format input for the ML model ---
    # Convert the validated Pydantic object into a 1-row pandas DataFrame.
    # The dictionary keys MUST match the exact column names the model saw during training.
    input_row = pd.DataFrame([{
        'Age'                       : data.age,
        'Gender'                    : data.gender,
        'Country'                   : data.country,
        'Academic_Level'            : data.academic_level,
        'Most_Used_Platform'        : data.most_used_platform,
        'Purpose_Of_Use'            : data.purpose_of_use,
        'Avg_Daily_Usage_Hours'     : data.avg_daily_usage_hours,
        'Daily_Unlocks'             : data.daily_unlocks,
        'Study_Hours'               : data.study_hours,
        'Physical_Activity_Hours'   : data.physical_activity_hours,
        'Sleep_Hours_Per_Night'     : data.sleep_hours_per_night,
        'Stress_Level'              : data.stress_level,
        'Grouped_country'           : country_group  # Engineered feature added here
    }])

    # --- Flow Step C: Run the ML prediction ---
    # `model.predict()` returns an array (e.g., [6.7777778]); `[0]` grabs the first/only value
    prediction = model.predict(input_row)[0]

    # --- Flow Step D: Return formatted JSON response ---
    # Convert NumPy float -> standard Python float, round to 2 decimal places (e.g., 6.78),
    # and wrap it in `PredictionResponse`
    return PredictionResponse(predicted_mental_health_score=round(float(prediction), 2))