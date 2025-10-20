import math
import pandas as pd
from math import sin, cos, radians, pi
import matplotlib.pyplot as plt
import numpy as np
import datetime as dt
from pathlib import Path
from tensorflow.keras.models import Sequential
from sklearn.model_selection import train_test_split
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# Import data
file =  "Marrakech_data.dat"   # 5 colonnes : Diffuse, Global, Temp, HR, Vent (tabulations)

# Coordonnées de Meknès en deg
lalt=33.89   #Laltitude
log=-5.55    #Longitude
alt=466      #Altitude

# Coordonnées de Meknès en radians
lalt1=math.radians(lalt)
log1=math.radians(log)
# longitude standard
Ls=0

DT=1
# Différence du temps
Dhg=4/60*(Ls-log)


#
I0=1367         # W/m² (constante solaire)

# Model ASHRAE
dtype = [('Month', int), ('A_ASHRAE', float), ('B_ASHRAE', float), ('C_ASHRAE', float)]

# Valeurs de A, B et C selon le modèle d'ASHRAE
data = [
    (1, 1230, 0.142, 0.058),
    (2, 1215, 0.144, 0.060),
    (3, 1186, 0.156, 0.071),
    (4, 1136, 0.180, 0.097),
    (5, 1104, 0.196, 0.121),
    (6, 1088, 0.205, 0.134),
    (7, 1085, 0.207, 0.136),
    (8, 1107, 0.201, 0.122),
    (9, 1152, 0.177, 0.092),
    (10, 1193, 0.160, 0.073),
    (11, 1221, 0.149, 0.063),
    (12, 1234, 0.142, 0.057)
]

pd_ashrae = pd.DataFrame(data)
pd_ashrae = pd_ashrae.astype(float)
pd_ashrae.columns = ['Date', 'A', 'B', 'C']

print("=============")
print()
print("=============")
# Create the structured NumPy array
data_ASHRAE = np.array(data, dtype=dtype)
print(data_ASHRAE)

# Arrays

# EL_Maghouchi_Model
Edirect_EL_Maghouchi = []
Ediffus_EL_Maghouchi = []
EG_EL_Maghouchi = []
# Model ASHRAE
Edirect_ASHRAE = []
Ediffus_ASHRAE = []
EG_ASHRAE = []
# Modèle de COOPER
Edirect_COOPER = []
Ediffus_COOPER = []
EG_COOPER = []


i = 0
mm = 0
albedo = 0.2

T9=[]
T99=[]
for m in range(1, 13):
    
    if m in [1, 3, 5, 7, 8, 10, 12]:
        Nj = 31
    elif m == 2:
        Nj = 28
    else:
        Nj = 30

    for Dm in range(1, Nj + 1):
        n = 0
        i += 1

        # REPLACE these 5 lines:
        J = Dm + 31*(m-1)
        if m >= 3:
            J = J - math.floor(0.4*m+2.3)
        else:
            J = J

        if J == 1:
            k = 1
            k1 = 24
        else:
            k = (J - 1) * 24 + 1
            k1 = J * 24


        # Access A, B, and C only if there is a match for the entered month
        matching_month = pd_ashrae['Date'] == m
        
        
        #matching_month = data_ASHRAE['Month'] == m
        if np.any(matching_month):
            A_ASHRAE = pd_ashrae.loc[matching_month, 'A'].iloc[0]
            B_ASHRAE = pd_ashrae.loc[matching_month, 'B'].iloc[0]
            C_ASHRAE = pd_ashrae.loc[matching_month, 'C'].iloc[0]

        else:
            print(f"No data found for the entered month {m}. Please enter a valid month.")
            exit()

        # La distance Terre-Soleil
        E0=1 + 0.033*math.cos((2*math.pi/365)*J)
        # Déclinaison solaire
        Dec=23.45*math.sin((2*math.pi/365)*(J+284))
        # Equation du temps
        Et=(450.8*math.sin(2*math.pi*J/365-0.026903)+595.4*math.sin(4*math.pi*J/365+0.352835))/3600




        # Model El Mghouchi
        fact_turbidité = 0.796 - 0.01*math.sin(math.radians(0.986*(J + 284)))

        T = np.arange(0, 24, 1)
        for T1 in T:
            # Temps solaire vrai en heures
            Tsv=T1-DT+Dhg+Et
            # Angle horraire
            w = math.radians(15*(12 - Tsv))
            # Elevation solaire
            h = math.asin(math.sin(lalt1)*math.sin(math.radians(Dec))+math.cos(lalt1)*math.cos(math.radians(Dec))*math.cos(w))
            # Elevation solaire/Azimut solaire
            #Azimut_solaire = math.asin((math.cos(Dec)*math.sin(w)/math.cos(h)))
            # Angle zénithale
            Oz = math.acos(math.sin(lalt1)*math.sin(math.radians(Dec))+math.cos(lalt1)*math.cos(math.radians(Dec))*math.cos(w))


            T99.append(mm)

            # Lever ou coucher du soleil
            if h >0:
                
                # Model El Mghouchi
                Edirect_EL_Maghouchi.append(I0*E0*fact_turbidité*math.exp(-0.13/math.sin(h))*math.sin(h))
                Ediffus_EL_Maghouchi.append(120 * fact_turbidité * math.exp(-1/(0.4511+math.sin(h))))
                EG_EL_Maghouchi.append(Edirect_EL_Maghouchi[-1]+Ediffus_EL_Maghouchi[-1])

                # Modèle de COOPER
                Edirect_COOPER.append(I0 * math.sin(h))
                Ediffus_COOPER.append(125 * (math.sin(h))**0.4)
                EG_COOPER.append(Edirect_COOPER[-1]+Ediffus_COOPER[-1])

                # Model ASHRAE
                Edirect_ASHRAE.append(A_ASHRAE * math.exp(-B_ASHRAE/math.cos(Oz)))
                Ediffus_ASHRAE.append(C_ASHRAE * Edirect_ASHRAE[-1])
                EG_ASHRAE.append(Edirect_ASHRAE[-1] * math.cos(Oz) + Ediffus_ASHRAE[-1])
                
                T99.pop(-1)
                
                T9.append(mm)
                mm += 1

#Resultats
El_Maghouchi_Model=[Edirect_EL_Maghouchi, Ediffus_EL_Maghouchi, EG_EL_Maghouchi]
COOPER_Model=[Edirect_COOPER, Ediffus_COOPER, EG_COOPER]
ASHRAE_Model=[Edirect_ASHRAE, Ediffus_ASHRAE, EG_ASHRAE]

print(T99)

# Plotting solar radiation components for all models in separate subplots

# Plot El_Maghouchi_Model
plt.figure(figsize=(12, 8))

# Edirect_EL_Maghouchi

plt.subplot(3, 1, 1)

plt.plot(T9, El_Maghouchi_Model[0], label='Edirect_EL_Maghouchi', linestyle='--', color='blue')
plt.xlabel('Temps (heures)')
plt.ylabel('Solar Radiation')
plt.title('El Maghouchi Model')
plt.legend()
plt.grid(True)

# Ediffus_EL_Maghouchi
plt.subplot(3, 1, 2)


plt.plot(T9, El_Maghouchi_Model[1], label='Ediffus_EL_Maghouchi', linestyle='--', color='orange')

plt.xlabel('Temps (heures)')
plt.ylabel('Solar Radiation')
plt.title('El Maghouchi Model')
plt.legend()
plt.grid(True)

# EG_EL_Maghouchi
plt.subplot(3, 1, 3)


plt.plot(T9, El_Maghouchi_Model[2], label='EG_EL_Maghouchi', linestyle='--', color='green')
plt.xlabel('Temps (heures)')
plt.ylabel('Solar Radiation')
plt.title('El Maghouchi Model')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()

# Plot COOPER_Model
plt.figure(figsize=(12, 8))

# Edirect_COOPER
plt.subplot(3, 1, 1)

plt.plot(T9, COOPER_Model[0], label='Edirect_COOPER', linestyle='-', color='blue')

plt.xlabel('Temps (heures)')
plt.ylabel('Solar Radiation')
plt.title('COOPER Model')
plt.legend()
plt.grid(True)

# Ediffus_COOPER
plt.subplot(3, 1, 2)
plt.plot(T9, COOPER_Model[1], label='Ediffus_COOPER', linestyle='-', color='orange')
plt.xlabel('Temps (heures)')
plt.ylabel('Solar Radiation')
plt.title('COOPER Model')
plt.legend()
plt.grid(True)

# EG_COOPER
plt.subplot(3, 1, 3)
plt.plot(T9, COOPER_Model[2], label='EG_COOPER', linestyle='-', color='green')
plt.xlabel('Temps (heures)')
plt.ylabel('Solar Radiation')
plt.title('COOPER Model')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()


# Plot ASHRAE_Model
plt.figure(figsize=(12, 8))

# Edirect_ASHRAE
plt.subplot(3, 1, 1)
plt.plot(T9, ASHRAE_Model[0], label='Edirect_ASHRAE', linestyle=':', color='blue')

plt.xlabel('Temps (heures)')
plt.ylabel('Solar Radiation')
plt.title('ASHRAE Model')
plt.legend()
plt.grid(True)

# Edirect_ASHRAE
plt.subplot(3, 1, 2)
plt.plot(T9, ASHRAE_Model[1], label='Ediffus_ASHRAE', linestyle=':', color='orange')
plt.xlabel('Temps (heures)')
plt.ylabel('Solar Radiation')
plt.title('ASHRAE Model')
plt.legend()
plt.grid(True)

# Edirect_ASHRAE
plt.subplot(3, 1, 3)
plt.plot(T9, ASHRAE_Model[2], label='EG_ASHRAE', linestyle=':', color='green')
plt.xlabel('Temps (heures)')
plt.ylabel('Solar Radiation')
plt.title('ASHRAE Model')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# =========================
# 7) RNN — prediction of (GHI)
# =========================

data = np.loadtxt(file)
I_diff = data[:, 0]   # Diffuse (W/m²)
I_glob = data[:, 1]   # Global  (W/m²)
T_air  = data[:, 2]   # Température (°C)
RH     = data[:, 3]   # Humidité relative (%)
Wind   = data[:, 4]   # Vent (m/s)

mask_valid = (I_diff > 0) & np.isfinite(I_glob)
I_diff, I_glob, T_air, RH, Wind = I_diff[mask_valid], I_glob[mask_valid], T_air[mask_valid], RH[mask_valid], Wind[mask_valid]

# Création du jeu de données
features = np.stack([I_diff, I_glob, T_air, RH, Wind], axis=1)
target = I_glob

# Normalisation
scaler_x = StandardScaler()
scaler_y = StandardScaler()
X_scaled = scaler_x.fit_transform(features)
y_scaled = scaler_y.fit_transform(target.reshape(-1, 1))


# Conversion en séquences pour RNN
def create_sequences(X, y, seq_len=24):
    Xs, ys = [], []
    for i in range(len(X) - seq_len):
        Xs.append(X[i:i+seq_len])
        ys.append(y[i+seq_len])
    return np.array(Xs), np.array(ys)

SEQ_LEN = 24  # séquence de 24h
X_seq, y_seq = create_sequences(X_scaled, y_scaled, SEQ_LEN)

# Split train/test
X_train, X_test, y_train, y_test = train_test_split(X_seq, y_seq, test_size=0.2, shuffle=False)

# -----------------------------
# Modèle RNN (Simple LSTM)
# -----------------------------
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

rnn_model = Sequential([
    LSTM(64, activation='tanh', input_shape=(SEQ_LEN, X_train.shape[2]), return_sequences=False),
    Dropout(0.2),
    Dense(32, activation='relu'),
    Dense(1)
])

rnn_model.compile(optimizer='adam', loss='mse', metrics=['mae'])

# Entraînement
es = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

history = rnn_model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=100,
    batch_size=32,
    verbose=1,
    callbacks=[es]
)

# Évaluation
y_pred_scaled = rnn_model.predict(X_test)
y_pred = scaler_y.inverse_transform(y_pred_scaled)
y_true = scaler_y.inverse_transform(y_test)

mae = mean_absolute_error(y_true, y_pred)
rmse = mean_squared_error(y_true, y_pred, squared=False)
r2 = r2_score(y_true, y_pred)

print("RNN (LSTM) — prédiction séquentielle GHI")
print(f"MAE  : {mae:.2f} W/m²")
print(f"RMSE : {rmse:.2f} W/m²")
print(f"R²   : {r2:.3f}")

# -----------------------------
# Visualisation
# -----------------------------
plt.figure(figsize=(10,5))
plt.plot(y_true[:200], label='Mesuré')
plt.plot(y_pred[:200], label='Prédit (RNN)', alpha=0.8)
plt.xlabel("Heures (extrait)")
plt.ylabel("Rayonnement global (W/m²)")
plt.title("RNN — Prédiction séquentielle du rayonnement global")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
