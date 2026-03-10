import joblib

model = joblib.load("model.pkl")

def predict_score(hours, attendance, sleep, previous):
    prediction = model.predict([[hours, attendance, sleep, previous]])
    return round(prediction[0], 2)