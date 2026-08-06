import os
import math
import numpy as np
import scipy.io.wavfile as wavfile
import matplotlib.pyplot as plt
import tensorflow as tf
import keras
from keras import ops

# Імпортуємо архітектуру з train.py
from train_diffusion_model import (
    DiffusionModel,
    log_spectrogram_to_audio,
    prepare_dataset,
    time_frames,
    widths,
    block_depth,
    batch_size,
    n_freqs,
    SAMPLE_RATE,
)

def main():
    checkpoint_path = "diffusion_model_178.weights.h5"
    output_dir = "inference"
    os.makedirs(output_dir, exist_ok=True)

    if not os.path.exists(checkpoint_path):
        print(f"Помилка: Файл ваг '{checkpoint_path}' не знайдено!")
        return

    print("--> Ініціалізація моделі...")
    model = DiffusionModel((time_frames, n_freqs), widths, block_depth)
    
    print("--> Адаптація нормалізатора...")
    val_dataset = prepare_dataset("train[80%:85%]")
    model.normalizer.adapt(val_dataset)
    
    # Прогрів архітектури
    dummy_images = keras.random.normal(shape=(batch_size, time_frames, n_freqs, 1))
    dummy_variances = keras.random.uniform(shape=(batch_size, 1, 1, 1))
    _ = model([dummy_images, dummy_variances])

    print(f"--> Завантаження навчених ваг з {checkpoint_path}...")
    model.load_weights(checkpoint_path)

    print("--> Отримання тестових зразків...")
    real_spectrograms = next(iter(val_dataset.take(1)))

    num_samples_to_test = 5
    generation_steps = 30  # Для меншого шуму 30 кроків більш ніж достатньо
    
    # ВСТАНОВЛЮЄМО РІВЕНЬ ШУМУ: t = 0.35 (це ~35% шуму і ~65% збереженого сигналу)
    noise_level_t = 0.35 

    for i in range(num_samples_to_test):
        print(f"\n--- Обробка тестового зразка №{i+1} (Шум: {int(noise_level_t*100)}%) ---")
        
        real_spec = real_spectrograms[i:i+1]
        normalized_spec = model.normalizer(real_spec, training=False)
        noise = keras.random.normal(shape=normalized_spec.shape)

        # Математично правильне зашумлення через дифузійний розклад (зберігає дисперсію)
        t_tensor = ops.ones((1, 1, 1, 1)) * noise_level_t
        noise_rates, signal_rates = model.diffusion_schedule(t_tensor)
        
        # Формула: signal_rate * оригінал + noise_rate * шум
        noisy_normalized_spec = signal_rates * normalized_spec + noise_rates * noise

        # Зберігаємо аудіо зашумленого варіанту для порівняння
        noisy_spec_denorm = model.denormalize(noisy_normalized_spec)
        noisy_audio = log_spectrogram_to_audio(noisy_spec_denorm).numpy()
        noisy_audio = noisy_audio / (np.max(np.abs(noisy_audio)) + 1e-6)
        
        wavfile.write(
            os.path.join(output_dir, f"sample_{i+1}_noisy.wav"),
            SAMPLE_RATE,
            (noisy_audio * 32767).astype(np.int16)
        )

        # Процес зворотньої дифузії (очищення починається з точки noise_level_t)
        print(f"--> Модель відновлює оригінал з {int(noise_level_t*100)}% шуму...")
        
        current_noisy = noisy_normalized_spec
        step_size = noise_level_t / generation_steps
        
        for step in range(generation_steps):
            diffusion_times = ops.ones((1, 1, 1, 1)) * (noise_level_t - step * step_size)
            n_rates, s_rates = model.diffusion_schedule(diffusion_times)
            
            # Прогноз шуму
            pred_noises, pred_images = model.denoise(
                current_noisy, n_rates, s_rates, training=False
            )
            
            # Крок назад до чистішого зображення
            next_diffusion_times = diffusion_times - step_size
            next_n_rates, next_s_rates = model.diffusion_schedule(next_diffusion_times)
            current_noisy = next_s_rates * pred_images + next_n_rates * pred_noises

        # Денормалізація відновленого результату
        restored_spec = model.denormalize(pred_images)
        restored_spec_numpy = restored_spec[0].numpy()

        # Візуалізація результатів (Оригінал vs Легкий Шум vs Відновлений)
        plt.figure(figsize=(12, 4))
        
        plt.subplot(1, 3, 1)
        plt.imshow(np.transpose(real_spec[0, :, :, 0]), aspect="auto", origin="lower", cmap="viridis")
        plt.title("Original")
        plt.axis("off")
        
        plt.subplot(1, 3, 2)
        plt.imshow(np.transpose(noisy_spec_denorm[0, :, :, 0]), aspect="auto", origin="lower", cmap="viridis")
        plt.title(f"{int(noise_level_t*100)}% Noisy")
        plt.axis("off")
        
        plt.subplot(1, 3, 3)
        plt.imshow(np.transpose(restored_spec_numpy[:, :, 0]), aspect="auto", origin="lower", cmap="viridis")
        plt.title("Restored")
        plt.axis("off")
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"comparison_sample_{i+1}.png"))
        plt.close()

        # Конвертація відновленої спектрограми в WAV
        restored_audio = log_spectrogram_to_audio(restored_spec).numpy()
        restored_audio = restored_audio / (np.max(np.abs(restored_audio)) + 1e-6)

        wavfile.write(
            os.path.join(output_dir, f"sample_{i+1}_restored.wav"),
            SAMPLE_RATE,
            (restored_audio * 32767).astype(np.int16)
        )
        print(f" Зразки збережено в 'inference/'")

    print("\n Тест завершено успішно!")

if __name__ == "__main__":
    main()