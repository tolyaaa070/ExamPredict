from fastapi import FastAPI
import uvicorn
import joblib
from pydantic import BaseModel

exam_app = FastAPI()


model = joblib.load('model.pkl')
scaler = joblib.load('scaler.pkl')

class PersonSchema(BaseModel):
    no_of_dependents : int
    education : str
    self_employed : str
    income_annum: int
    loan_amount: int
    loan_term: int
    cibil_score: int
    residential_assets_value: int
    commercial_assets_value : int
    luxury_assets_value: int
    bank_asset_value : int

@exam_app.post('/predict/')
async def exam(person : PersonSchema):
    dict_p = person.dict()

    new_ed = dict_p.pop('education')
    new_ed0_1 = [
        1 if new_ed == "Not Graduate" else 0,
    ]
    new_empl = dict_p.pop('self_employed')
    new_empl0_1 = [
        1 if new_empl == "Yes" else 0,
    ]
    features = list(dict_p.values()) + new_ed0_1 + new_empl0_1
    scaled = scaler.transform([features])
    pred = model.predict(scaled)[0]
    proba = model.predict_proba(scaled)[0][1]

    return {"pred ": pred,
            "вероятность": f'{round(proba) * 100} % '}


if __name__ == '__main__':
    uvicorn.run(exam_app, host = '127.0.0.1', port=8000)



