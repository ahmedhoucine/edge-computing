import numpy as np
import matplotlib.pyplot as plt
from keras.models import Sequential
from keras.layers import LSTM, Dense
from sklearn.model_selection import train_test_split

# 1. Génération d'un signal ECG synthétique complet
def ecg_cycle(t):
    return (
        0.1 * np.sin(2 * np.pi * t * 1) +
        -0.15 * np.exp(-((t - 0.25) ** 2) / 0.001) +
        1.0 * np.exp(-((t - 0.3) ** 2) / 0.0005) +
        -0.2 * np.exp(-((t - 0.35) ** 2) / 0.001) +
        0.3 * np.exp(-((t - 0.5) ** 2) / 0.01)
    )

# Génération de 10 cycles ECG
t_single = np.linspace(0, 1, 500)  # 1 cycle = 500 points
cycle = ecg_cycle(t_single)
full_signal = np.tile(cycle, 10)  # 10 cycles
t_total = np.linspace(0, 10, len(full_signal))

# Ajout d'un bruit léger pour réalisme
noise = 0.02 * np.random.normal(size=full_signal.shape)
full_signal += noise

# 2. Sous-échantillonnage (simulation de la transmission MQTT réduite)
sampling_factor = 5  # Garder 1 point sur 5 (réduction de 80%)
sampled_indices = np.arange(0, len(full_signal), sampling_factor)
sampled_signal = full_signal[sampled_indices]

# 3. Création des séquences pour l'entraînement LSTM
sequence_length = 50  # Nombre de points d'entrée pour prédire le suivant
X, y = [], []

for i in range(len(sampled_signal) - sequence_length):
    X.append(sampled_signal[i:i + sequence_length])
    y.append(sampled_signal[i + sequence_length])

X = np.array(X)
y = np.array(y)

# Reshape pour LSTM : [samples, timesteps, features]
X = X.reshape((X.shape[0], X.shape[1], 1))

# Séparation en données d'entraînement et de test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

print(f"Forme de X_train : {X_train.shape}")
print(f"Forme de y_train : {y_train.shape}")

# 4. Construction du modèle LSTM
model = Sequential([
    LSTM(64, input_shape=(sequence_length, 1), return_sequences=False),
    Dense(1)
])

model.compile(optimizer='adam', loss='mse')
model.summary()

# 5. Entraînement du modèle
history = model.fit(X_train, y_train, 
                    epochs=20, 
                    batch_size=32, 
                    validation_data=(X_test, y_test))

# 6. Prédiction sur l'ensemble de test
y_pred = model.predict(X_test)

# 7. Visualisation des résultats
plt.figure(figsize=(15, 5))

# Courbe de perte
plt.subplot(1, 3, 1)
plt.plot(history.history['loss'], label='Loss (entraînement)')
plt.plot(history.history['val_loss'], label='Loss (validation)')
plt.title('Courbe de perte pendant l\'entraînement')
plt.xlabel('Epochs')
plt.ylabel('Loss (MSE)')
plt.legend()
plt.grid(True)

# Comparaison signal original vs reconstruit
plt.subplot(1, 3, 2)
original_test = full_signal[sampled_indices][sequence_length:][:len(y_test)]
plt.plot(original_test[:200], label='Signal original sous-échantillonné', alpha=0.7)
plt.plot(y_pred[:200], label='Prédiction LSTM', linestyle='--', color='red')
plt.title('Prédiction LSTM (200 premiers points)')
plt.xlabel('Index')
plt.ylabel('Amplitude (mV)')
plt.legend()
plt.grid(True)

# Reconstruction complète avec LSTM
plt.subplot(1, 3, 3)

# Méthode itérative pour reconstruire tout le signal
def reconstruct_signal_lstm(model, initial_sequence, num_points):
    reconstructed = list(initial_sequence.flatten())
    
    for _ in range(num_points):
        last_sequence = np.array(reconstructed[-sequence_length:]).reshape(1, sequence_length, 1)
        next_point = model.predict(last_sequence, verbose=0)[0, 0]
        reconstructed.append(next_point)
    
    return np.array(reconstructed)

# Reconstruction à partir des premiers 50 points
initial_seq = sampled_signal[:sequence_length]
reconstructed_full = reconstruct_signal_lstm(model, initial_seq, len(sampled_signal) - sequence_length)

plt.plot(full_signal[::sampling_factor], label='Signal sous-échantillonné', alpha=0.5)
plt.plot(reconstructed_full, label='Signal reconstruit LSTM', linestyle='--', color='red')
plt.title('Reconstruction complète avec LSTM')
plt.xlabel('Index')
plt.ylabel('Amplitude (mV)')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()

# 8. Calcul de l'erreur quadratique moyenne
from sklearn.metrics import mean_squared_error

mse = mean_squared_error(y_test, y_pred)
print(f"\nErreur Quadratique Moyenne (MSE) : {mse:.6f}")

# Sauvegarde du modèle pour une utilisation ultérieure
model.save('ecg_lstm_model.keras')
print("Modèle sauvegardé sous 'ecg_lstm_model.keras'")