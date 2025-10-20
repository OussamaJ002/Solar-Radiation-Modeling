# Solar-Radiation-Modeling

🌞 Solar Radiation Modeling — Marrakech
📘 Description

This project models and predicts global solar irradiance (GHI) for Meknès / Marrakech using both empirical models and a Recurrent Neural Network (RNN).

The script calculates hourly solar radiation components (direct, diffuse, and global) for three classical empirical models, then uses a deep learning approach (LSTM) to predict the same variable from measured meteorological data.

⚙️ Methodology

1️⃣ Empirical Models

Three well-known analytical models are implemented:

Model	Description
El Maghouchi	Uses an atmospheric turbidity factor depending on the day of the year

ASHRAE	Empirical model with monthly parameters A, B, and C

COOPER	Simplified trigonometric model based on solar elevation

Each model computes:

Direct irradiance (beam component)

Diffuse irradiance (scattered component)

Global irradiance (sum of direct + diffuse) for each daylight hour over a full year.

The models use:

Solar geometry (declination, hour angle, zenith and elevation angles)

Earth–Sun distance correction

Equation of time for solar time adjustment

All models are plotted for visual comparison of their irradiance variations.

2️⃣ Input Data — Experimental File

The file Marrakech_data.dat contains measured meteorological data with five tab-separated columns:

Column	Description
1	Diffuse irradiance (W/m²)
2	Global irradiance (W/m²)
3	Air temperature (°C)
4	Relative humidity (%)
5	Wind speed (m/s)

These are used later in the RNN model.

3️⃣ RNN — Sequential Prediction of GHI

After the physical models, a Recurrent Neural Network (RNN) based on LSTM layers is built to predict the global irradiance directly from measured data.

🔍 Objective

Predict GHI at time (t + 1) using the last 24 hours of:

Diffuse irradiance

Global irradiance

Air temperature

Relative humidity

Wind speed

🧩 Model Workflow

Load and clean the dataset (np.loadtxt)

Build input features (I_diff, I_glob, T_air, RH, Wind) and target (I_glob)

Normalize the data using StandardScaler

Create 24-hour input sequences for the RNN

Split data into train/test (80% / 20%)

Train an LSTM-based RNN model:

LSTM(64) → Dropout(0.2) → Dense(32) → Dense(1)

Evaluate with MAE, RMSE, and R²

Plot predicted vs. measured GHI

4️⃣ Evaluation Metrics

After training, the following metrics are displayed:

Metric	Description
MAE	Mean Absolute Error
RMSE	Root Mean Square Error
R²	Coefficient of determination (accuracy measure)

📊 Visualization

The script produces:

Separate plots for each empirical model showing direct, diffuse, and global radiation.

A comparison plot between measured vs. predicted GHI for the RNN model.

🧰 Technologies Used

Language: Python 3.8+

Core Libraries: numpy, pandas, matplotlib, math, datetime

Machine Learning: tensorflow.keras, scikit-learn

Statistical Tools: statsmodels

🧠 Summary
Step	Purpose
1	Compute theoretical solar irradiance using 3 empirical models
2	Load measured meteorological data
3	Train an RNN to predict GHI from real data
4	Evaluate and visualize model performance
