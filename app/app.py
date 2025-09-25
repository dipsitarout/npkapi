from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np

# Load your trained model
model = joblib.load('npk_model.pkl')

# Define request schema
class SoilInput(BaseModel):
    Temparature: float
    Humidity: float
    Moisture: float
    Soil_Type: str

app = FastAPI()

@app.post('/predict')
async def predict(data: SoilInput):
    # Prepare input for model (one-hot encode Soil_Type)
    input_dict = data.dict()
    # Example: one-hot encoding for Soil_Type
    soil_types = ['Loamy', 'Sandy', 'Clay', 'Silty']  # Update as per your model
    soil_type_vector = [1 if input_dict['Soil_Type'] == st else 0 for st in soil_types]
    features = [input_dict['Temparature'], input_dict['Humidity'], input_dict['Moisture']] + soil_type_vector
    features = np.array(features).reshape(1, -1)
    pred = model.predict(features)
    return {
        "Nitrogen": float(pred[0][0]),
        "Phosphorous": float(pred[0][1]),
        "Potassium": float(pred[0][2])
    }
