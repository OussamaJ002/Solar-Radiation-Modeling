import math
import matplotlib.pyplot as plt
import numpy as np
import datetime as dt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from sklearn.model_selection import train_test_split
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX

# Coordonnées de Meknès en deg
lalt=33.89
log=-5.55
alt=466
# Coordonnées de Meknès en rad
lalt1=math.radians(lalt)
log1=math.radians(log)
# longitude standard
Ls=0

DT=1
# Différence du temps
Dhg=4/60*(Ls-log)
#
I0=1367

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
# Create the structured NumPy array
data_ASHRAE = np.array(data, dtype=dtype)

# Arrays
Temps = []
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

for m in range(1, 13):
    #mm += 1
    
    if m in [1, 3, 5, 7, 8, 10, 12]:
        Nj = 31
    elif m == 2:
        Nj = 28
    else:
        Nj = 30

    for Dm in range(1, Nj + 1):
        n = 0
        i += 1
        J = Dm + 31 * (m - 1)

        # Nombre de jours de l'année
        J= Dm + 31*(m-1)
        if m >= 3:
            J = (dt.date(2025, m, Dm) - dt.date(2025, 1, 1)).days + 1
        else:
            J=J

        if J == 1:
            k = 1
            k1 = 24
        else:
            k = (J - 1) * 24 + 1
            k1 = J * 24


        # Access A, B, and C only if there is a match for the entered month
        matching_month = data_ASHRAE['Month'] == m
        if np.any(matching_month):
            A_ASHRAE = data_ASHRAE[matching_month]['A_ASHRAE'][0]
            B_ASHRAE = data_ASHRAE[matching_month]['B_ASHRAE'][0]
            C_ASHRAE = data_ASHRAE[matching_month]['C_ASHRAE'][0]
        else:
            print(f"No data found for the entered month {m}. Please enter a valid month.")
            exit()

        # La distance Terre-Soleil
        E0=1 + 0.033*math.cos((360/365)*J)
        # Déclinaison solaire
        Dec=23.45*math.sin((360/365)*(J+284))
        # Equation du temps
        Et=(450.8*math.sin(2*math.pi*J/365-0.026903)+595.4*math.sin(4*math.pi*J/365+0.352835))/3600


        # Heure de lever et de coucher de soleil
        def Lever_et_coucher_du_soleil(lalt, Dec):
            wsr=math.acos(-math.tan(math.radians(lalt))*math.tan(math.radians(Dec)))
            wss=-wsr
            hss=12-(1/15)*wss
            hsr=12+(1/15)*wss
            d=hsr-hss

            return wsr, wss, hsr, hss, d


        # Model El Mghouchi
        fact_turbidité = 0.796 - 0.01*math.sin(0.986*(J + 284))

        T = np.arange(0, 24, 1)
        for T1 in T:
            # Temps solaire vrai en heures
            Tsv=T1-DT+Dhg+Et
            # Angle horraire
            w=15*(12-Tsv)
            # Elevation solaire
            h = math.asin(math.sin(lalt1)*math.sin(math.radians(Dec))+math.cos(lalt1)*math.cos(math.radians(Dec))*math.cos(w))
            # Elevation solaire/Azimut solaire
            #Azimut_solaire = math.asin((math.cos(Dec)*math.sin(w)/math.cos(h)))
            # Angle zénithale
            Oz = math.acos(math.sin(lalt1)*math.sin(math.radians(Dec))+math.cos(lalt1)*math.cos(math.radians(Dec))*math.cos(w))


            # Lever ou coucher du soleil
            if h >=0:
                Temps.append(Tsv)
                
                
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
                
                T9.append(mm)
                mm += 1
#print(len(T9))
#Resultats
El_Maghouchi_Model=[Edirect_EL_Maghouchi, Ediffus_EL_Maghouchi, EG_EL_Maghouchi]
COOPER_Model=[Edirect_COOPER, Ediffus_COOPER, EG_COOPER]
ASHRAE_Model=[Edirect_ASHRAE, Ediffus_ASHRAE, EG_ASHRAE]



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

#plt.plot(T9, El_Maghouchi_Model[0], label='Edirect_EL_Maghouchi', linestyle='--', color='blue')
plt.plot(T9, El_Maghouchi_Model[1], label='Ediffus_EL_Maghouchi', linestyle='--', color='orange')
#plt.plot(T9, El_Maghouchi_Model[2], label='EG_EL_Maghouchi', linestyle='--', color='green')
plt.xlabel('Temps (heures)')
plt.ylabel('Solar Radiation')
plt.title('El Maghouchi Model')
plt.legend()
plt.grid(True)

# EG_EL_Maghouchi
plt.subplot(3, 1, 3)

#plt.plot(T9, El_Maghouchi_Model[0], label='Edirect_EL_Maghouchi', linestyle='--', color='blue')
#plt.plot(T9, El_Maghouchi_Model[1], label='Ediffus_EL_Maghouchi', linestyle='--', color='orange')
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
#plt.plot(T9, COOPER_Model[1], label='Ediffus_COOPER', linestyle='-', color='orange')
#plt.plot(T9, COOPER_Model[2], label='EG_COOPER', linestyle='-', color='green')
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
#plt.plot(T9, ASHRAE_Model[1], label='Ediffus_ASHRAE', linestyle=':', color='orange')
#plt.plot(T9, ASHRAE_Model[2], label='EG_ASHRAE', linestyle=':', color='green')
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
#plt.tight_layout(): Adjust layout for better appearance
plt.tight_layout()
plt.show()

file_path = 'C:\\Users\\Admin\\Desktop\\Gisement solaire\\Marrakech data.dat'
data_Marrakech = np.loadtxt(file_path)

# Données des radiations solaires diffus et globales
data_Marrakech_diffus = data_Marrakech[:, 0]
data_Marrakech_global = data_Marrakech[:, 1]

data_Marrakech_diffus_1 = np.sum(data_Marrakech_diffus)
data_Marrakech_global_1 = np.sum(data_Marrakech_global)

# Données des radiations solaires diffus et globales des  modeles

El_Maghouchi_Model_diffus = np.sum(El_Maghouchi_Model[1])
El_Maghouchi_Model_global = np.sum(El_Maghouchi_Model[2])

ASHRAE_Model_diffus = np.sum(ASHRAE_Model[1])
ASHRAE_Model_global = np.sum(ASHRAE_Model[2])

COOPER_Model_diffus = np.sum(COOPER_Model[1])
COOPER_Model_global = np.sum(COOPER_Model[2])

# Mean Bias Error OF THE 3 MODELS
# Mean Bias Error of El Maghouchi Model
MBE_EL_Maghouchi_Diffus=(El_Maghouchi_Model_diffus-data_Marrakech_diffus_1)/len(El_Maghouchi_Model[1])
MBE_EL_Maghouchi_Global=(El_Maghouchi_Model_global-data_Marrakech_global_1)/len(El_Maghouchi_Model[2])

# Mean Bias Error of ASHRAE Model
MBE_ASHRAE_DIFFUS=(ASHRAE_Model_diffus-data_Marrakech_diffus_1)/len(ASHRAE_Model[1])
MBE_ASHRAE_Global=(ASHRAE_Model_global-data_Marrakech_global_1)/len(ASHRAE_Model[2])

# Mean Bias Error of ASHRAE Model
MBE_COOPER_DIFFUS=(COOPER_Model_diffus-data_Marrakech_diffus_1)/len(COOPER_Model[1])
MBE_COOPER_Global=(COOPER_Model_global-data_Marrakech_global_1)/len(COOPER_Model[2])

v_EL_Maghouchi = abs(MBE_EL_Maghouchi_Global)
v_ASHRAE = abs(MBE_ASHRAE_Global)
v_COOPER = abs(MBE_COOPER_Global)


if v_EL_Maghouchi < v_ASHRAE and v_EL_Maghouchi < v_COOPER:
    print("Le modele El Maghouchi est le plus précis")
elif v_ASHRAE < v_EL_Maghouchi and v_ASHRAE < v_COOPER:
    print("Le modele ASHRAE est le plus précis")
elif v_COOPER < v_ASHRAE and v_COOPER < v_EL_Maghouchi:
    print("Le modele COOPER est le plus précis")


data21 = np.loadtxt('C:\\Users\\Admin\\Desktop\\Gisement solaire\\Marrakech data.dat')
#Modele de prédiction
X = data21[:, [0, 2, 3]]
y = data21[:, 1]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model_prediction = Sequential()
model_prediction.add(Dense(64, activation='relu', input_shape=(X_train.shape[1],)))
model_prediction.add(Dense(1))
model_prediction.compile(optimizer='adam', loss='mean_squared_error')
model_prediction.fit(X_train, y_train, epochs=10, batch_size=32, validation_data=(X_test, y_test))
#Modele de prévision
radiation_globale = data21[:, 1]
model_forecasting = SARIMAX(endog=radiation_globale, order=(3, 2, 3))
results = model_forecasting.fit()
forecast_steps = 10
forecast = results.forecast(steps=forecast_steps)
print("Prévisions de radiation globale pour les prochains {} pas de temps :".format(forecast_steps))
print(forecast)


