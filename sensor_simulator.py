import numpy as np
import paho.mqtt.client as mqtt
import time

# Paramètres MQTT
MQTT_BROKER = "localhost"  # ou l'adresse du broker
MQTT_PORT = 1883
MQTT_TOPIC = "ecg/sensor"

# Fonction pour générer un cycle ECG synthétique
def ecg_cycle(t):
    return (
        0.1 * np.sin(2 * np.pi * t * 1) +
        -0.15 * np.exp(-((t - 0.25) ** 2) / 0.001) +
        1.0 * np.exp(-((t - 0.3) ** 2) / 0.0005) +
        -0.2 * np.exp(-((t - 0.35) ** 2) / 0.001) +
        0.3 * np.exp(-((t - 0.5) ** 2) / 0.01)
    )

# Génération du signal ECG complet
t_full = np.linspace(0, 1, 500)  # 1 cycle = 500 points
cycle = ecg_cycle(t_full)
ecg_signal = np.tile(cycle, 5)  # 5 cycles

# Ajout d'un petit bruit pour réalisme
noise = 0.02 * np.random.normal(size=ecg_signal.shape)
ecg_signal += noise

# Réduction de l'échantillonnage (exemple : 5 points par cycle)
sample_indices = np.linspace(0, len(ecg_signal) - 1, 200, dtype=int)  # 40 points par cycle × 5 cycles
#sample_indices = np.linspace(0, len(ecg_signal) - 1, 100, dtype=int)  # 20 points par cycle × 5 cycles
#sample_indices = np.linspace(0, len(ecg_signal) - 1, 25, dtype=int)  # 5 points par cycle × 5 cycles

sampled_ecg = ecg_signal[sample_indices]

# Connexion MQTT
client = mqtt.Client()
client.connect(MQTT_BROKER, MQTT_PORT, 60)

# Envoi des échantillons
for i, value in enumerate(sampled_ecg):
    message = f"{i}:{value}"
    client.publish(MQTT_TOPIC, message)
    print(f"Envoyé : {message}")
    time.sleep(0.05)  # simulation d'un délai

client.disconnect()