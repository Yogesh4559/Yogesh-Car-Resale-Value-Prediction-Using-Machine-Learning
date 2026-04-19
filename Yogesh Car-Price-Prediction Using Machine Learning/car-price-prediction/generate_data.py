import pandas as pd
import numpy as np
import os

np.random.seed(42)
n = 3000

brands = [
    'Maruti Suzuki', 'Hyundai', 'Tata', 'Mahindra', 'Kia',
    'Honda', 'Toyota', 'Renault', 'Volkswagen', 'Skoda',
    'MG', 'Ford', 'Nissan', 'BMW', 'Mercedes-Benz', 'Audi'
]

models_map = {
    'Maruti Suzuki': ['Swift', 'Baleno', 'Dzire', 'Alto', 'Wagon R', 'Vitara Brezza', 'Ertiga', 'Celerio', 'Ignis', 'S-Cross'],
    'Hyundai':       ['i20', 'Creta', 'Verna', 'Grand i10', 'Tucson', 'Venue', 'Alcazar', 'Exter', 'i10', 'Aura'],
    'Tata':          ['Nexon', 'Harrier', 'Safari', 'Tiago', 'Tigor', 'Punch', 'Altroz', 'Nexon EV', 'Nano', 'Zest'],
    'Mahindra':      ['Scorpio', 'XUV700', 'Thar', 'Bolero', 'XUV300', 'KUV100', 'Marazzo', 'Scorpio-N', 'TUV300', 'BE 6'],
    'Kia':           ['Seltos', 'Sonet', 'Carnival', 'EV6', 'Carens', 'Clavis'],
    'Honda':         ['City', 'Amaze', 'Jazz', 'WR-V', 'CR-V', 'Elevate', 'HR-V'],
    'Toyota':        ['Innova Crysta', 'Fortuner', 'Glanza', 'Urban Cruiser', 'Camry', 'Hilux', 'Rumion', 'Hyryder'],
    'Renault':       ['Kwid', 'Triber', 'Kiger', 'Duster', 'Lodgy'],
    'Volkswagen':    ['Polo', 'Vento', 'Taigun', 'Virtus', 'Tiguan'],
    'Skoda':         ['Rapid', 'Octavia', 'Superb', 'Kushaq', 'Slavia', 'Kodiaq'],
    'MG':            ['Hector', 'ZS EV', 'Astor', 'Gloster', 'Comet EV'],
    'Ford':          ['EcoSport', 'Endeavour', 'Figo', 'Aspire', 'Freestyle'],
    'Nissan':        ['Magnite', 'Kicks', 'Terrano', 'GT-R'],
    'BMW':           ['3 Series', '5 Series', 'X1', 'X3', 'X5', '7 Series', 'X7'],
    'Mercedes-Benz': ['C-Class', 'E-Class', 'GLC', 'GLE', 'A-Class', 'S-Class', 'GLA'],
    'Audi':          ['A4', 'A6', 'Q3', 'Q5', 'Q7', 'Q8'],
}

fuel_types    = ['Petrol', 'Diesel', 'CNG', 'Electric', 'Hybrid']
transmissions = ['Manual', 'Automatic']

locations = [
    'Chennai', 'Mumbai', 'Delhi', 'Bengaluru', 'Hyderabad',
    'Kolkata', 'Pune', 'Ahmedabad', 'Jaipur', 'Lucknow',
    'Madurai', 'Coimbatore', 'Surat', 'Nagpur', 'Indore',
    'Bhopal', 'Patna', 'Kochi', 'Chandigarh', 'Visakhapatnam',
    'Thiruvananthapuram', 'Mysuru', 'Nashik', 'Vadodara', 'Agra'
]

brand_base_price = {
    'Maruti Suzuki': 700000, 'Hyundai': 900000, 'Tata': 800000,
    'Mahindra': 1100000, 'Kia': 1000000, 'Honda': 950000,
    'Toyota': 1400000, 'Renault': 650000, 'Volkswagen': 1100000,
    'Skoda': 1200000, 'MG': 1300000, 'Ford': 900000,
    'Nissan': 750000, 'BMW': 4500000, 'Mercedes-Benz': 5500000, 'Audi': 5000000,
}

city_multiplier = {
    'Mumbai': 1.08, 'Delhi': 1.07, 'Bengaluru': 1.06, 'Hyderabad': 1.05,
    'Pune': 1.04, 'Chennai': 1.04, 'Kolkata': 1.02, 'Ahmedabad': 1.02,
    'Jaipur': 1.00, 'Lucknow': 0.98, 'Madurai': 0.97, 'Coimbatore': 0.98,
    'Surat': 1.00, 'Nagpur': 0.97, 'Indore': 0.97, 'Bhopal': 0.96,
    'Patna': 0.94, 'Kochi': 1.01, 'Chandigarh': 1.01, 'Visakhapatnam': 0.97,
    'Thiruvananthapuram': 0.98, 'Mysuru': 0.97, 'Nashik': 0.98,
    'Vadodara': 0.99, 'Agra': 0.95,
}

brand_probs = [0.18,0.12,0.10,0.09,0.07,0.06,0.06,0.05,0.04,0.04,0.03,0.03,0.03,0.03,0.03,0.04]
data = []
current_year = 2024

for _ in range(n):
    brand    = np.random.choice(brands, p=brand_probs)
    model    = np.random.choice(models_map[brand])
    year     = np.random.randint(2008, 2024)
    mileage  = np.random.randint(5000, 180000)
    location = np.random.choice(locations)

    if brand in ['BMW', 'Mercedes-Benz', 'Audi']:
        fuel = np.random.choice(fuel_types, p=[0.30, 0.50, 0.00, 0.15, 0.05])
    elif brand in ['Tata', 'MG']:
        fuel = np.random.choice(fuel_types, p=[0.35, 0.30, 0.05, 0.25, 0.05])
    else:
        fuel = np.random.choice(fuel_types, p=[0.42, 0.38, 0.10, 0.05, 0.05])

    transmission = np.random.choice(transmissions,
        p=[0.55, 0.45] if brand not in ['BMW','Mercedes-Benz','Audi'] else [0.05, 0.95])

    car_age   = current_year - year
    base      = brand_base_price[brand]
    city_mult = city_multiplier.get(location, 1.0)

    depreciation = 1.0
    for yr in range(car_age):
        rate = 0.17 if yr < 3 else 0.10
        depreciation *= (1 - rate)
    depreciation = max(depreciation, 0.12)

    price = base * depreciation
    price -= mileage * 0.80
    if fuel == 'Diesel':   price += 40000
    if fuel == 'Electric': price += 80000
    if fuel == 'CNG':      price += 20000
    if fuel == 'Hybrid':   price += 50000
    if transmission == 'Automatic': price += 35000
    price *= city_mult
    price *= np.random.uniform(0.90, 1.10)
    price  = max(75000, round(price, -3))

    data.append([brand, model, year, mileage, fuel, transmission, location, price])

df = pd.DataFrame(data, columns=[
    'Brand','Model','Year','Mileage','Fuel_Type','Transmission','Location','Selling_Price'
])

for col in ['Mileage', 'Location']:
    mask = np.random.choice([True, False], size=n, p=[0.03, 0.97])
    df.loc[mask, col] = np.nan

os.makedirs('data', exist_ok=True)
df.to_csv('data/car_data.csv', index=False)
print(f"Dataset saved: {len(df)} rows")
print(df[['Brand','Model','Year','Mileage','Fuel_Type','Location','Selling_Price']].head(10))
print("\nPrice Stats (INR):")
print(df['Selling_Price'].describe().apply(lambda x: f"Rs.{x:,.0f}"))
