import os
import math
import numpy as np
import scipy.io.wavfile as wavfile
import tensorflow as tf
import keras

# Імпортуємо константи, датасет та архітектуру з твого основного train.py
from train_diffusion_model import (
    DiffusionModel,
    log_spectrogram_to_audio,
    prepare_dataset,
    time_frames,
    n_freqs,
    widths,
    block_depth,
    batch_size,
    learning_rate,
    weight_decay,
    SAMPLE_RATE,
)

# Нові параметри для донавчання
NEW_EPOCHS = 300
LOG_EVERY_N_EPOCHS = 5

"""
## Модифікований розумний калбек для інференсу
"""
class SmartInferenceCallback(keras.callbacks.Callback):
    def __init__(self, sample_batch, save_dir="results", run_every=5):
        super().__init__()
        self.sample_batch = sample_batch
        self.save_dir = save_dir
        self.run_every = run_every
        
    def on_epoch_end(self, epoch, logs=None):
        # Реальний номер епохи з урахуванням того, що ми продовжуємо навчання
        actual_epoch = epoch + 1
        
        # Перевірка: запускаємо інференс тільки кожну N-ту епоху
        if actual_epoch % self.run_every != 0:
            return
            
        print(f"\n--> [Епоха {actual_epoch}] Запуск тестового інференсу з 35% шуму...")
        
        # Беремо перший зразок з батчу
        real_spec = self.sample_batch[0:1] 
        normalized_spec = self.model.normalizer(real_spec, training=False)
        noise = keras.random.normal(shape=normalized_spec.shape)
        
        # Зашумлюємо за канонами дифузії на 35%
        noise_level_t = 0.35
        t_tensor = keras.ops.ones((1, 1, 1, 1)) * noise_level_t
        noise_rates, signal_rates = self.model.diffusion_schedule(t_tensor)
        noisy_normalized_spec = signal_rates * normalized_spec + noise_rates * noise
        
        # 1. Зберігаємо зашумлений оригінал, щоб було з чим порівняти
        noisy_spec_denorm = self.model.denormalize(noisy_normalized_spec)
        noisy_audio = log_spectrogram_to_audio(noisy_spec_denorm).numpy()
        noisy_audio = noisy_audio / (np.max(np.abs(noisy_audio)) + 1e-6)
        wavfile.write(
            f"{self.save_dir}/val_epoch_{actual_epoch}_35percent_NOISY.wav", 
            SAMPLE_RATE, 
            (noisy_audio * 32767).astype(np.int16)
        )
        
        # 2. Модель намагається очистити цей зразок (20 кроків для швидкості)
        current_noisy = noisy_normalized_spec
        generation_steps = 20
        step_size = noise_level_t / generation_steps
        
        for step in range(generation_steps):
            diffusion_times = keras.ops.ones((1, 1, 1, 1)) * (noise_level_t - step * step_size)
            n_rates, s_rates = self.model.diffusion_schedule(diffusion_times)
            pred_noises, pred_images = self.model.denoise(
                current_noisy, n_rates, s_rates, training=False
            )
            next_diffusion_times = diffusion_times - step_size
            next_n_rates, next_s_rates = self.model.diffusion_schedule(next_diffusion_times)
            current_noisy = next_s_rates * pred_images + next_n_rates * pred_noises
            
        # 3. Зберігаємо відновлений результат
        restored_spec = self.model.denormalize(pred_images)
        restored_audio = log_spectrogram_to_audio(restored_spec).numpy()
        restored_audio = restored_audio / (np.max(np.abs(restored_audio)) + 1e-6)
        wavfile.write(
            f"{self.save_dir}/val_epoch_{actual_epoch}_RESTORED.wav", 
            SAMPLE_RATE, 
            (restored_audio * 32767).astype(np.int16)
        )
        print(f"--> Аудіо збережено в результати для епохи {actual_epoch}!")

"""
## Головний процес донавчання
"""
def main():
    checkpoint_path = "checkpoints/diffusion_model.weights.h5"
    
    if not os.path.exists(checkpoint_path):
        print(f"Помилка: Файл ваг {checkpoint_path} не знайдено! Спочатку запустіть базовий train.py")
        return

    print("--> Завантаження датасетів...")
    train_dataset = prepare_dataset("train[:80%]")
    val_dataset = prepare_dataset("train[80%:]")

    print("--> Створення архітектури моделі...")
    model = DiffusionModel((time_frames, n_freqs), widths, block_depth)
    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=learning_rate, weight_decay=weight_decay),
        loss=tf.keras.losses.MeanSquaredError(),
    )

    print("--> Адаптація шару нормалізації (щоб відновити стан)...")
    model.normalizer.adapt(train_dataset)

    print("--> Побудова внутрішнього графу моделі (прогрів)...")
    dummy_images = keras.random.normal(shape=(batch_size, time_frames, n_freqs, 1))
    dummy_variances = keras.random.uniform(shape=(batch_size, 1, 1, 1))
    _ = model([dummy_images, dummy_variances])

    print(f"--> Ініціалізація успішна. Завантажуємо ваги з {checkpoint_path}...")
    model.load_weights(checkpoint_path)

    # Налаштовуємо калбек збереження найкращих ваг під час донавчання
    checkpoint_callback = keras.callbacks.ModelCheckpoint(
        filepath=checkpoint_path, 
        save_weights_only=True,
        monitor="val_n_loss", 
        mode="min", 
        save_best_only=True, 
        verbose=1,
    )

    # Беремо один тестовий батч з валідаційного сету для нашого розумного інференсу
    sample_batch = next(iter(val_dataset.take(1)))
    smart_logger = SmartInferenceCallback(sample_batch, run_every=LOG_EVERY_N_EPOCHS)

    # Калбек для збереження картинок спектрограм теж обгортаємо, щоб спрацьовував раз на 5 епох
    visualizer_callback = keras.callbacks.LambdaCallback(
        on_epoch_end=lambda epoch, logs: model.plot_images(epoch) if (epoch + 1) % LOG_EVERY_N_EPOCHS == 0 else None
    )

    print(f"--> Починаємо донавчання на {NEW_EPOCHS} епох...")
    model.fit(
        train_dataset,
        epochs=NEW_EPOCHS,
        validation_data=val_dataset,
        callbacks=[
            visualizer_callback,
            smart_logger,
            checkpoint_callback,
        ],
    )

    print("--> Навчання завершено. Зберігаємо фінальну збудовану модель...")
    model.save("checkpoints/final_model.keras")

if __name__ == "__main__":
    main()