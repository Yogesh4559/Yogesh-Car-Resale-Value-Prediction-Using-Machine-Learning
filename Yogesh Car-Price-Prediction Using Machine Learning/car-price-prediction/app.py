from flask import Flask, render_template, request, jsonify
import pandas as pd
import pickle
import json
import numpy as np

app = Flask(__name__)

with open('models/car_price_model.pkl', 'rb') as f:
    model = pickle.load(f)
with open('models/encoders.pkl', 'rb') as f:
    encoders = pickle.load(f)
with open('models/model_meta.json') as f:
    meta = json.load(f)

FEATURES     = meta['features']
OPTIONS      = meta['options']
METRICS      = meta['metrics']
CURRENT_YEAR = meta['current_year']

MODELS_MAP = {
    'Maruti Suzuki': ['Swift','Baleno','Dzire','Alto','Wagon R','Vitara Brezza','Ertiga','Celerio','Ignis','S-Cross'],
    'Hyundai':       ['i20','Creta','Verna','Grand i10','Tucson','Venue','Alcazar','Exter','i10','Aura'],
    'Tata':          ['Nexon','Harrier','Safari','Tiago','Tigor','Punch','Altroz','Nexon EV','Nano','Zest'],
    'Mahindra':      ['Scorpio','XUV700','Thar','Bolero','XUV300','KUV100','Marazzo','Scorpio-N','TUV300','BE 6'],
    'Kia':           ['Seltos','Sonet','Carnival','EV6','Carens','Clavis'],
    'Honda':         ['City','Amaze','Jazz','WR-V','CR-V','Elevate','HR-V'],
    'Toyota':        ['Innova Crysta','Fortuner','Glanza','Urban Cruiser','Camry','Hilux','Rumion','Hyryder'],
    'Renault':       ['Kwid','Triber','Kiger','Duster','Lodgy'],
    'Volkswagen':    ['Polo','Vento','Taigun','Virtus','Tiguan'],
    'Skoda':         ['Rapid','Octavia','Superb','Kushaq','Slavia','Kodiaq'],
    'MG':            ['Hector','ZS EV','Astor','Gloster','Comet EV'],
    'Ford':          ['EcoSport','Endeavour','Figo','Aspire','Freestyle'],
    'Nissan':        ['Magnite','Kicks','Terrano','GT-R'],
    'BMW':           ['3 Series','5 Series','X1','X3','X5','7 Series','X7'],
    'Mercedes-Benz': ['C-Class','E-Class','GLC','GLE','A-Class','S-Class','GLA'],
    'Audi':          ['A4','A6','Q3','Q5','Q7','Q8'],
}

@app.route('/')
def home():
    return render_template('index.html', options=OPTIONS, metrics=METRICS, models_map=MODELS_MAP)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data         = request.get_json()
        brand        = data['brand']
        model_name   = data['model_name']
        year         = int(data['year'])
        mileage      = float(data['mileage'])
        fuel_type    = data['fuel_type']
        transmission = data['transmission']
        location     = data['location']

        car_age          = CURRENT_YEAR - year
        mileage_per_year = mileage / max(car_age, 1)
        is_luxury        = 1 if brand in ['BMW', 'Mercedes-Benz', 'Audi'] else 0
        is_electric      = 1 if fuel_type == 'Electric' else 0

        def encode(col, val):
            le = encoders[col]
            return int(le.transform([val])[0]) if val in le.classes_ else 0

        fv = [
            encode('Brand',        brand),
            encode('Model',        model_name),
            year,
            car_age,
            mileage,
            mileage_per_year,
            encode('Fuel_Type',    fuel_type),
            encode('Transmission', transmission),
            encode('Location',     location),
            is_luxury,
            is_electric,
        ]

        input_df   = pd.DataFrame([fv], columns=FEATURES)
        prediction = float(model.predict(input_df)[0])
        prediction = max(50000, round(prediction, -3))

        low  = round(prediction * 0.92, -3)
        high = round(prediction * 1.08, -3)

        # Convert to lakhs for display
        def to_lakhs(v):
            return round(v / 100000, 2)

        return jsonify({
            'success':      True,
            'price':        prediction,
            'price_low':    low,
            'price_high':   high,
            'price_lakhs':  to_lakhs(prediction),
            'low_lakhs':    to_lakhs(low),
            'high_lakhs':   to_lakhs(high),
            'car_age':      car_age,
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400

@app.route('/get_models/<brand>')
def get_models(brand):
    return jsonify(MODELS_MAP.get(brand, []))

@app.route('/models_info')
def models_info():
    return jsonify(METRICS)

if __name__ == '__main__':
    app.run(debug=True, port=5000)
