import os
import math
import numpy as np
import scipy.io.wavfile as wavfile
import matplotlib.pyplot as plt
import tensorflow as tf
import keras
from keras import ops

# Імпортуємо нові змінні та архітектуру з оновленого train.py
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

    print("--> Ініціалізація та побудова моделі...")
    # Наша модель очікує кортеж розмірів (64, 128)
    model = DiffusionModel((time_frames, n_freqs), widths, block_depth)
    
    print("--> Адаптація нормалізатора під аудіо-діапазон...")
    # Беремо шматочок валідаційного сету
    val_dataset = prepare_dataset("train[80%:85%]")
    model.normalizer.adapt(val_dataset)
    
    # Швидкий прогрів архітектури моделі (тепер n_freqs = 128)
    dummy_images = keras.random.normal(shape=(batch_size, time_frames, n_freqs, 1))
    dummy_variances = keras.random.uniform(shape=(batch_size, 1, 1, 1))
    _ = model([dummy_images, dummy_variances])

    print(f"--> Завантаження навчених ваг з {checkpoint_path}...")
    model.load_weights(checkpoint_path)

    # Витягуємо один реальний батч спектрограм для тесту
    print("--> Отримання тестових зразків з датасету...")
    real_spectrograms = next(iter(val_dataset.take(1)))

    # Виберемо перші кілька зразків для тесту
    num_samples_to_test = 5
    generation_steps = 50  # Кількість кроків для очищення звуку

    for i in range(num_samples_to_test):
        print(f"\n--- Обробка тестового зразка №{i+1} ---")
        
        # 1. Беремо оригінальну спектрограму та нормалізуємо її через шар моделі
        real_spec = real_spectrograms[i:i+1]  # Shape: (1, 64, 128, 1)
        normalized_spec = model.normalizer(real_spec, training=False)

        # 2. Створюємо чистий випадковий шум
        noise = keras.random.normal(shape=normalized_spec.shape)

        # 3. Змішуємо за твоєю умовою: 80% шуму та 20% оригінального зображення
        # У дифузійних моделях сума квадратів коефіцієнтів має дорівнювати 1 для збереження дисперсії,
        # але для прямого математичного змішування за твоїм запитом:
        noisy_normalized_spec = 0.2 * normalized_spec + 0.8 * noise

        # Зберігаємо аудіо суто зашумленого варіанту (до відновлення)
        noisy_spec_denorm = model.denormalize(noisy_normalized_spec)
        noisy_audio = log_spectrogram_to_audio(noisy_spec_denorm).numpy()
        noisy_audio = noisy_audio / (np.max(np.abs(noisy_audio)) + 1e-6)
        
        wavfile.write(
            os.path.join(output_dir, f"sample_{i+1}_noisy.wav"),
            SAMPLE_RATE,
            (noisy_audio * 32767).astype(np.int16)
        )
        print(f" Зашумлений файл збережено: sample_{i+1}_noisy.wav")

        # 4. Запускаємо процес зворотньої дифузії (очищення)
        # Починаємо не з чистого шуму, а з нашого зашумленого файлу
        print(f"--> Модель намагається повернути оригінал ({generation_steps} кроків)...")
        
        current_noisy = noisy_normalized_spec
        step_size = 1.0 / generation_steps
        
        # Симулюємо дифузійне очищення починаючи з t = 0.8 (оскільки там 80% шуму)
        for step in range(generation_steps):
            diffusion_times = ops.ones((1, 1, 1, 1)) * (0.8 - step * (0.8 / generation_steps))
            noise_rates, signal_rates = model.diffusion_schedule(diffusion_times)
            
            # Прогнозуємо шум за допомогою нашої UNet мережі
            pred_noises, pred_images = model.denoise(
                current_noisy, noise_rates, signal_rates, training=False
            )
            
            # Переходимо до наступного (менш зашумленого) кроку
            next_diffusion_times = diffusion_times - (step_size * 0.8)
            next_noise_rates, next_signal_rates = model.diffusion_schedule(next_diffusion_times)
            current_noisy = next_signal_rates * pred_images + next_noise_rates * pred_noises

        # 5. Деnormalізація відновленого результату
        restored_spec = model.denormalize(pred_images)
        restored_spec_numpy = restored_spec[0].numpy()

        # 6. Візуалізація результатів для порівняння (Оригінал vs Зашумлений vs Відновлений)
        plt.figure(figsize=(12, 4))
        
        plt.subplot(1, 3, 1)
        plt.imshow(np.transpose(real_spec[0, :, :, 0]), aspect="auto", origin="lower", cmap="viridis")
        plt.title("Original")
        plt.axis("off")
        
        plt.subplot(1, 3, 2)
        plt.imshow(np.transpose(noisy_spec_denorm[0, :, :, 0]), aspect="auto", origin="lower", cmap="viridis")
        plt.title("80% Noisy")
        plt.axis("off")
        
        plt.subplot(1, 3, 3)
        plt.imshow(np.transpose(restored_spec_numpy[:, :, 0]), aspect="auto", origin="lower", cmap="viridis")
        plt.title("Restored")
        plt.axis("off")
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"comparison_sample_{i+1}.png"))
        plt.close()

        # 7. Конвертація відновленої спектрограми в аудіо файл
        restored_audio = log_spectrogram_to_audio(restored_spec).numpy()
        restored_audio = restored_audio / (np.max(np.abs(restored_audio)) + 1e-6)

        wavfile.write(
            os.path.join(output_dir, f"sample_{i+1}_restored.wav"),
            SAMPLE_RATE,
            (restored_audio * 32767).astype(np.int16)
        )
        print(f" Відновлений файл збережено: sample_{i+1}_restored.wav")

    print(f"\n Всі результати успішно збережено в папку '{output_dir}'!")

if __name__ == "__main__":
    main()
