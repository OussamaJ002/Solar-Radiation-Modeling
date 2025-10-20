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



# -*- coding: utf-8 -*-
# ------------------------------------------------------------
# Comparaison des modèles El Maghouchi / Cooper / ASHRAE
# contre mesures Global (fichier 5 colonnes : Diffuse | Global | Temp | HR | Vent)
# ------------------------------------------------------------

# =========================
# 0) PARAMÈTRES & DONNÉES
# =========================

data_mar = pd.read_csv(file, delimiter='\t')
data_mar.columns = ['I_diff', 'I_glob', 'T_air', 'RH', 'Wind']
print("==========================")
print("Show the marrakech file")
print(data_mar)
print("==========================")




# Coordonnées (Marrakech par défaut — cohérent avec ton fichier)
LAT_DEG = 31.63
LON_DEG = -8.01
ALT_M   = 466




LS = 0.0                # Longitude standard (Maroc ~ UTC+0)
DT = 1.0                # pas horaire (h)
LAT_RAD = math.radians(LAT_DEG)

# Charger les mesures
# Ton extrait montre des tabulations -> np.loadtxt() sans delimiter explicite marche.
data = np.loadtxt(file)
I_diff = data[:, 0]     # Diffuse (W/m²)
I_glob = data[:, 1]     # Global  (W/m²)
T_air  = data[:, 2]     # Temp (°C)
RH     = data[:, 3]     # Humidité relative (%)
Wind   = data[:, 4]     # Vent (m/s)

N = len(I_glob)         # devrait être ~ 24*365 (=8760) pour une année
if N % 24 != 0:
    print(f"[Avertissement] Nombre de lignes ({N}) pas multiple de 24 : vérifie ton fichier.")
NDAYS = N // 24

# =========================
# 1) OUTILS GÉOMÉTRIQUES
# =========================

# Mois non bissextile
MONTH_LEN = [31,28,31,30,31,30,31,31,30,31,30,31]
MONTH_EDGE = np.cumsum([0] + MONTH_LEN)  # [0,31,59,...,365]

def day_to_month(day_idx_1based):
    """Convertit un jour julien (1..365) en numéro de mois (1..12)."""
    # Cherche m tel que MONTH_EDGE[m-1] < J <= MONTH_EDGE[m]
    for m in range(1, 13):
        if MONTH_EDGE[m-1] < day_idx_1based <= MONTH_EDGE[m]:
            return m
    return 12

def E0_correction(J):
    # Correction Terre-Soleil
    return 1.0 + 0.033 * math.cos(2*math.pi*J/365.0)

def declination_deg(J):
    # Déclinaison en degrés
    return 23.45 * math.sin(2*math.pi*(J + 284)/365.0)

def equation_of_time_hours(J):
    # Équation du temps (heures) — forme courante
    return (450.8*math.sin(2*math.pi*J/365 - 0.026903)
          + 595.4*math.sin(4*math.pi*J/365 + 0.352835)) / 3600.0

def hour_angle_rad(Tsv):
    # 15° par heure -> radians
    return math.radians(15.0 * (12.0 - Tsv))

def elevation_rad(lat_rad, dec_deg, w_rad):
    dec = math.radians(dec_deg)
    return math.asin(math.sin(lat_rad)*math.sin(dec) + math.cos(lat_rad)*math.cos(dec)*math.cos(w_rad))

def zenith_rad(lat_rad, dec_deg, w_rad):
    dec = math.radians(dec_deg)
    return math.acos(math.sin(lat_rad)*math.sin(dec) + math.cos(lat_rad)*math.cos(dec)*math.cos(w_rad))

def Dhg_hours(Ls, lon):
    # Différence de longitude (heures) : 4 min par degré
    return (4.0/60.0) * (Ls - lon)

# =========================
# 2) CONSTANTES ASHRAE (par mois)
# =========================
# (A, B, C) pour mois 1..12
ASHRAE_ABC = {
    1:  (1230, 0.142, 0.058),
    2:  (1215, 0.144, 0.060),
    3:  (1186, 0.156, 0.071),
    4:  (1136, 0.180, 0.097),
    5:  (1104, 0.196, 0.121),
    6:  (1088, 0.205, 0.134),
    7:  (1085, 0.207, 0.136),
    8:  (1107, 0.201, 0.122),
    9:  (1152, 0.177, 0.092),
    10: (1193, 0.160, 0.073),
    11: (1221, 0.149, 0.063),
    12: (1234, 0.142, 0.057),
}

# =========================
# 3) TABLEAUX PLEIN FORMAT
# =========================
EG_EL_full = np.full(N, np.nan)
EG_AS_full = np.full(N, np.nan)
EG_CO_full = np.full(N, np.nan)


test = np.full(N, np.nan)
# =========================
# 4) BOUCLE ANNUELLE (JOURS x HEURES)
# =========================

Dhg = Dhg_hours(LS, LON_DEG)
i=0
# On parcourt les jours 1..NDAYS (si N=8760, NDAYS=365)
for day0 in range(NDAYS):
    J = day0 + 1                       # jour julien 1..365
    m = day_to_month(J)                # mois (1..12) pour ASHRAE
    A, B, C = ASHRAE_ABC[m]

    E0 = E0_correction(J)
    Dec_deg = declination_deg(J)
    Et = equation_of_time_hours(J)

    # facteur de turbidité El Maghouchi (en radians, cohérent)
    fact_turb = 0.796 - 0.01 * math.sin(2*math.pi*(J + 284)/365.0)

    for hour in range(24):
        # index absolu dans 0..N-1
        idx = day0*24 + hour
        
        test[i]=idx
        i+=1
        if idx >= N:
            break

        # Temps solaire vrai
        Tsv = hour - DT + Dhg + Et
        w = hour_angle_rad(Tsv)

        # Élévation & zénith
        h  = elevation_rad(LAT_RAD, Dec_deg, w)
        Oz = zenith_rad(LAT_RAD, Dec_deg, w)

        if h < 0:
            # Nuit : on ne remplit rien (reste NaN)
            continue

        # Protection numérique près lever/coucher
        sinh = max(1e-6, math.sin(h))
        cosz = max(1e-6, math.cos(Oz))

        # --- Modèle El Maghouchi (global horizontal)
        Edir_el   = I0 * E0 * fact_turb * math.exp(-0.13/sinh) * sinh
        Ediff_el  = 120.0 * fact_turb * math.exp(-1.0/(0.4511 + sinh))
        Eglob_el  = Edir_el + Ediff_el

        # --- Modèle Cooper (global horizontal)
        Edir_co   = I0 * sinh
        Ediff_co  = 125.0 * (sinh**0.4)
        Eglob_co  = Edir_co + Ediff_co

        # --- Modèle ASHRAE (global horizontal)
        Edn_as    = A * math.exp(-B / cosz)      # beam on normal
        Ediff_as  = C * Edn_as
        Eglob_as  = Edn_as * cosz + Ediff_as     # horizontal

        # Écriture plein format à l’index de l’heure courante
        EG_EL_full[idx] = Eglob_el
        EG_CO_full[idx] = Eglob_co
        EG_AS_full[idx] = Eglob_as



# =========================
# 5) MÉTRIQUES ALIGNÉES
# =========================

# Masque "jour" léger côté mesures pour écarter bruit ~0 la nuit
day_mask = I_glob > 0.0

mask_EL = (~np.isnan(EG_EL_full)) & np.isfinite(I_glob) & day_mask
mask_CO = (~np.isnan(EG_CO_full)) & np.isfinite(I_glob) & day_mask
mask_AS = (~np.isnan(EG_AS_full)) & np.isfinite(I_glob) & day_mask

print("Nb points valides -> EL:", mask_EL.sum(), "AS:", mask_AS.sum(), "CO:", mask_CO.sum())

print("========================================================================================================")
data_computed_gpt = pd.DataFrame({'Time':test,
                                  'Eg':EG_EL_full})
mask_computed_gpt = I_glob > 5
filterd_computed_gpt = data_computed_gpt[day_mask]
print(filterd_computed_gpt)


print("New dataframe of data computed by model made by gpt we want to check the length of data")
print(EG_EL_full[day_mask])
print("========================================================================================================")



print("========================================================================================================")
print("Dataframe made by me")
test_1 = pd.DataFrame({
    'Temps' : T9,
    'EG_EL_Maghouchi': EG_EL_Maghouchi
})

print("We show time")
print(test_1)
print("========================================================================================================")





def mbe(yhat, y):
    return np.mean(yhat - y)
def mae(yhat, y):
    return np.mean(np.abs(yhat - y))
def rmse(yhat, y):
    return np.sqrt(np.mean((yhat - y)**2))

# Séries alignées (même index)
MBE_EL = mbe(EG_EL_full[mask_EL], I_glob[mask_EL])
MAE_EL = mae(EG_EL_full[mask_EL], I_glob[mask_EL])
RMSE_EL = rmse(EG_EL_full[mask_EL], I_glob[mask_EL])

MBE_CO = mbe(EG_CO_full[mask_CO], I_glob[mask_CO])
MAE_CO = mae(EG_CO_full[mask_CO], I_glob[mask_CO])
RMSE_CO = rmse(EG_CO_full[mask_CO], I_glob[mask_CO])

MBE_AS = mbe(EG_AS_full[mask_AS], I_glob[mask_AS])
MAE_AS = mae(EG_AS_full[mask_AS], I_glob[mask_AS])
RMSE_AS = rmse(EG_AS_full[mask_AS], I_glob[mask_AS])

print("El Maghouchi -> MBE: %.3f, MAE: %.3f, RMSE: %.3f" % (MBE_EL, MAE_EL, RMSE_EL))
print("Cooper       -> MBE: %.3f, MAE: %.3f, RMSE: %.3f" % (MBE_CO, MAE_CO, RMSE_CO))
print("ASHRAE       -> MBE: %.3f, MAE: %.3f, RMSE: %.3f" % (MBE_AS, MAE_AS, RMSE_AS))

# Choix du "meilleur" — je recommande RMSE (mais tu peux changer)
rmse_vals = {"ElMaghouchi": RMSE_EL, "Cooper": RMSE_CO, "ASHRAE": RMSE_AS}
best = min(rmse_vals, key=rmse_vals.get)
print(f"==> Modèle gagnant (RMSE) : {best}")

# =========================
# Use RNN to do predictions
# =========================







# =========================
# 6) ANN pour PRÉDICTION instantanée du GHI
# =========================
# Objectif : prédire I_glob (GHI mesuré) à l’instant t à partir de:
# - géométrie solaire (cosz, sin(h), E0*I0*cosz ~ clair-ciel),
# - encodage calendrier (jour & heure en sin/cos),
# - variables météo (Temp, HR, Vent).
# Remarque: on N'UTILISE PAS I_diff comme feature pour éviter une « aide » trop facile.

# ---------- Fonctions utilitaires géométrie (réutilisent tes defs plus haut) ----------
def features_for_index(idx, lat_rad, ls, lon):
    """Construit les features géométriques pour l'index horaire absolu idx (0..N-1)."""
    J = (idx // 24) + 1                   # jour julien 1..365
    hour = idx % 24                       # heure locale 0..23
    Et = equation_of_time_hours(J)        # h
    Dhg = Dhg_hours(ls, lon)              # h
    Tsv = hour - DT + Dhg + Et
    w   = hour_angle_rad(Tsv)
    dec = declination_deg(J)
    h   = elevation_rad(LAT_RAD, dec, w)
    Oz  = zenith_rad(LAT_RAD, dec, w)
    cosz = max(0.0, math.cos(Oz))
    sinh = max(0.0, math.sin(h))
    E0  = E0_correction(J)

    # Encodage cyclique du jour & de l'heure
    day_sin  = math.sin(2*pi*J/365.0)
    day_cos  = math.cos(2*pi*J/365.0)
    hr_sin   = math.sin(2*pi*hour/24.0)
    hr_cos   = math.cos(2*pi*hour/24.0)

    # Estimateur clair-ciel simple (puissance extra-atmosphérique projetée horizontale)
    I0_clear = I0 * E0 * cosz  # W/m² (0 la nuit)

    return np.array([cosz, sinh, I0_clear, day_sin, day_cos, hr_sin, hr_cos])



# ---------- Construction du jeu de données (X, y) ----------
# On génère les features géométriques pour chaque heure, puis on concatène météo.
geom_feats = np.vstack([features_for_index(i, LAT_RAD, LS, LON_DEG) for i in range(N)])   # (N, 7)
meteo_feats = np.stack([T_air, RH, Wind], axis=1)                                         # (N, 3)

X_all = np.hstack([geom_feats, meteo_feats])  # (N, 10) = [cosz, sinh, I0_clear, day_sin, day_cos, hr_sin, hr_cos, T, RH, Wind]
y_all = I_glob.copy()                          # cible = GHI mesuré

# ---------- Filtrage « jour » pour apprentissage (éviter les zéros de nuit) ----------
# On apprend quand cosz>0 (soleil géométriquement au-dessus de l’horizon) ET GHI > petit seuil
mask_day_learn = (X_all[:, 0] > 0.0) & (y_all > 5.0)  # X_all[:,0] = cosz
X = X_all[mask_day_learn]
y = y_all[mask_day_learn]

print("ANN — échantillons jour pour l'apprentissage :", X.shape[0])

# ---------- Split / scaling ----------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

# ---------- Modèle ANN ----------
model = Sequential([
    Dense(128, activation='relu', input_shape=(X_train.shape[1],)),
    Dropout(0.2),
    Dense(64, activation='relu'),
    Dense(1)  # sortie continue : GHI (W/m²)
])

model.compile(optimizer='adam', loss='mse', metrics=['mae'])

# Early stopping pour éviter l'overfitting
es = EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)

hist = model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=200,
    batch_size=64,
    callbacks=[es],
    verbose=0
)

# ---------- Évaluation ----------
y_pred = model.predict(X_test, verbose=0).ravel()
mae = mean_absolute_error(y_test, y_pred)
rmse = mean_squared_error(y_test, y_pred, squared=False)
r2 = r2_score(y_test, y_pred)

print("ANN (prédiction instantanée GHI) -> MAE: %.1f W/m², RMSE: %.1f W/m², R²: %.3f" % (mae, rmse, r2))

# (Optionnel) métrique %MBE sur le test
p_mbe = 100.0 * np.mean(y_pred - y_test) / (np.mean(y_test) + 1e-9)
print("ANN (test) -> %%MBE: %.2f%%" % p_mbe)



# Comparaison sur l’ensemble test
plt.figure(figsize=(6,6))
plt.scatter(y_test, y_pred, alpha=0.4, edgecolor='k')
plt.plot([0, max(y_test)], [0, max(y_test)], 'r--', label='y = x')
plt.xlabel("GHI mesuré (W/m²)")
plt.ylabel("GHI prédit (W/m²)")
plt.title("Prédiction instantanée du rayonnement global (ANN)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# Distribution des erreurs
errors = y_pred - y_test
plt.figure(figsize=(6,4))
plt.hist(errors, bins=40, color='orange', alpha=0.7)
plt.xlabel("Erreur (Prédit - Mesuré)")
plt.ylabel("Fréquence")
plt.title("Distribution des erreurs (ANN)")
plt.grid(True)
plt.tight_layout()
plt.show()
