#  Vehicle Mileage Predictor (km/L)

A Streamlit app that predicts a car's mileage in **km/L** and works out the running cost per km in **₹**. You enter specs in units that Indian car buyers actually use (cc, BHP, km/h) and the app handles the conversion behind the scenes.

I made this to learn feature engineering and regularised linear models, and to see how much work it takes to bridge the gap between a model's training units and what a user expects to type.

## What it does

You enter:

- Number of cylinders
- Engine capacity (cc)
- Max power (BHP)
- 0–100 km/h pickup time (seconds)
- Manufacturing year
- Origin continent
- Current petrol price (₹ / litre)

You get:

- Predicted mileage in km/L
- Running cost in ₹ per km
- An efficiency class: high or low mileage

## How it works

The data is the UCI **Auto MPG** dataset (about 400 cars). `auto_model.py`:

1. Fills the few missing horsepower values with the median
2. Adds engineered features: power-to-weight ratio, displacement per cylinder, weight per cylinder and car age
3. One-hot encodes the origin column
4. Splits the data 80/20
5. Trains a pipeline of `PolynomialFeatures` (degree 2), `RobustScaler` and `Ridge` (alpha 5)
6. Prints MAE, RMSE, R² and a classification report for low vs. high mileage
7. Saves the model, feature columns and median weight to `mpg_model.pkl`

The model was trained on miles per gallon, so the app converts the results to km/L. Engine size and acceleration are also converted from Indian units back to the dataset's units before prediction.

## Running it

You need Python 3.9 or newer.

```bash
pip install -r requirements.txt
python auto_model.py
streamlit run app.py
```

Note the training script is called `auto_model.py` in this project. If the app complains that the model file is missing, that is the script to run first. (The error message in `app.py` says `model.py`, which is a leftover I haven't fixed yet.) The first run needs internet to download the dataset.

## Files

```
mileage/
├── app.py            # Streamlit interface
├── auto_model.py     # trains the model and saves mpg_model.pkl
├── requirements.txt
└── README.md
```

`requirements.txt`:

```
streamlit
pandas
numpy
scikit-learn
joblib
ucimlrepo
```

## Things to be aware of

- **The model only knows cars from 1970 to 1982.** That's the range in the dataset. Whatever year you pick is clipped into that range, so predictions for modern cars are rough at best.
- **Weight is not an input.** The app uses the dataset's median vehicle weight for every car, which limits accuracy.
- **Origin is simplified.** The dataset only has three origins (USA, Europe, Japan). I map Europe to Europe, Asia and Africa to Japan, and everything else to USA.
- **The efficiency class threshold** is based on 23 MPG, which is roughly 9.8 km/L.
- Test scores come from one train/test split with a fixed seed, so treat them as a rough guide.

## Ideas for later

- Add vehicle weight as an input
- Train on a newer dataset with modern Indian cars
- Compare with tree-based models and use cross-validation
- Let the user choose petrol, diesel or CNG

## Built with

Python, Streamlit, pandas, NumPy, scikit-learn, joblib, ucimlrepo

## Data

[UCI Auto MPG dataset](https://archive.ics.uci.edu/dataset/9/auto+mpg)
