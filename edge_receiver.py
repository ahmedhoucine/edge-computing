import paho.mqtt.client as mqtt
import matplotlib.pyplot as plt
import numpy as np

# Paramètres MQTT
MQTT_BROKER = "localhost"
MQTT_PORT = 1883
MQTT_TOPIC = "ecg/sensor"

# Stockage des données reçues
received_indices = []
received_values = []

# Callback de réception MQTT
def on_message(client, userdata, msg):
    try:
        payload = msg.payload.decode()
        index, value = payload.split(":")
        received_indices.append(int(index))
        received_values.append(float(value))
        print(f"Reçu : index={index}, valeur={value}")
    except Exception as e:
        print(f"Erreur de parsing : {e}")

# Connexion MQTT
client = mqtt.Client()
client.on_message = on_message
client.connect(MQTT_BROKER, MQTT_PORT, 60)
client.subscribe(MQTT_TOPIC)

print("En attente des données MQTT...")
client.loop_start()

# Attendre 10 secondes pour recevoir les données
import time
time.sleep(10)
client.loop_stop()

# Reconstruction et affichage
if received_values:
    plt.figure(figsize=(12, 4))
    
    # Affichage des points échantillonnés
    plt.subplot(1, 2, 1)
    plt.scatter(received_indices, received_values, color='red', label='Points échantillonnés')
    plt.title("Points reçus via MQTT")
    plt.xlabel("Index")
    plt.ylabel("Amplitude (mV)")
    plt.legend()
    plt.grid(True)
    
    # Tracé de la reconstruction linéaire
    plt.subplot(1, 2, 2)
    plt.plot(received_indices, received_values, 'r-o', label='Signal reconstruit (linéaire)')
    plt.title("Reconstruction du signal ECG")
    plt.xlabel("Index")
    plt.ylabel("Amplitude (mV)")
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.show()
else:
    print("Aucune donnée reçue.")