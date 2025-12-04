import paho.mqtt.client as mqtt
import numpy as np
import matplotlib.pyplot as plt
from keras.models import load_model
import time

# Paramètres MQTT
MQTT_BROKER = "localhost"
MQTT_PORT = 1883
MQTT_TOPIC = "ecg/sensor"

# Chargement du modèle LSTM pré-entraîné
model = load_model('ecg_lstm_model.keras')
sequence_length = 50

# Buffer pour stocker les dernières valeurs reçues
buffer_size = sequence_length * 2
ecg_buffer = []
reconstructed_signal = []

# Callback de réception MQTT
def on_message(client, userdata, msg):
    try:
        payload = msg.payload.decode()
        index, value = payload.split(":")
        value = float(value)
        
        ecg_buffer.append(value)
        
        # Garder seulement les derniers points
        if len(ecg_buffer) > buffer_size:
            ecg_buffer.pop(0)
        
        # Dès qu'on a assez de points, on fait une prédiction
        if len(ecg_buffer) >= sequence_length:
            # Préparation de la séquence pour le LSTM
            sequence = np.array(ecg_buffer[-sequence_length:]).reshape(1, sequence_length, 1)
            predicted_value = model.predict(sequence, verbose=0)[0, 0]
            
            reconstructed_signal.append(predicted_value)
            print(f"Point reçu: {value:.4f} | Prédit: {predicted_value:.4f}")
            
    except Exception as e:
        print(f"Erreur: {e}")

# Connexion MQTT
client = mqtt.Client()
client.on_message = on_message
client.connect(MQTT_BROKER, MQTT_PORT, 60)
client.subscribe(MQTT_TOPIC)

print("Edge LSTM Receiver en attente de données...")
client.loop_start()

# Attendre 20 secondes pour recevoir suffisamment de données
time.sleep(20)
client.loop_stop()

# Visualisation des résultats
if reconstructed_signal:
    plt.figure(figsize=(12, 4))
    
    # Points reçus via MQTT
    plt.subplot(1, 2, 1)
    plt.plot(ecg_buffer, 'bo-', markersize=4, label='Points MQTT reçus')
    plt.title(f"Données MQTT reçues ({len(ecg_buffer)} points)")
    plt.xlabel("Index")
    plt.ylabel("Amplitude (mV)")
    plt.legend()
    plt.grid(True)
    
    # Signal reconstruit par LSTM
    plt.subplot(1, 2, 2)
    plt.plot(reconstructed_signal, 'r-', linewidth=2, label='Signal reconstruit (LSTM)')
    plt.title(f"Signal ECG reconstruit ({len(reconstructed_signal)} points)")
    plt.xlabel("Index")
    plt.ylabel("Amplitude (mV)")
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.show()
    
    # Sauvegarde du signal reconstruit
    plt.savefig("ecg_reconstructed_plot.png", dpi=300)
    print("Plot sauvegardé sous 'ecg_reconstructed_plot.png'")
else:
    print("Pas assez de données pour la reconstruction.")