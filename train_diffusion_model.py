import os
import math
import numpy as np
import scipy.io.wavfile as wavfile
import matplotlib.pyplot as plt
import tensorflow as tf
import tensorflow_datasets as tfds

# Налаштування бекенду Keras 3
os.environ["KERAS_BACKEND"] = "tensorflow"
import keras
from keras import layers
from keras import ops

"""
## Hyperparameters
"""
# data
dataset_name = "spoken_digit"
dataset_repetitions = 1
num_epochs = 50

# НОВІ РОЗМІРИ: 64 фрейми часу, 128 частотних бінів (STFT замість Mel)
time_frames = 64
n_freqs = 128  

plot_diffusion_steps = 20

# sampling
min_signal_rate = 0.02
max_signal_rate = 0.95

# architecture
embedding_dims = 32
embedding_max_frequency = 1000.0
widths = [32, 64, 96, 128]
block_depth = 2

# optimization
batch_size = 64
ema = 0.999
learning_rate = 1e-3
weight_decay = 1e-4

# Оновлені параметри аудіо-пайплайну (як у колеги)
SAMPLE_RATE = 8000
DURATION = 1.0
N_SAMPLES = int(SAMPLE_RATE * DURATION)
N_FFT = 254       # Дає рівно 128 частотних бінів (254 // 2 + 1)
HOP_LENGTH = 128
WIN_LENGTH = 254

"""
## Audio Utilities (Inversion за логікою колеги)
"""
def log_spectrogram_to_audio(spectrogram):
    """
    Конвертує лінійну логарифмічную спектрограму (формат колеги)
    назад в аудіо-сигнал за допомогою Гріффіна-Лімма з динамічним вирівнюванням фази.
    """
    spec = tf.squeeze(spectrogram)
    
    # Міняємо осі назад, якщо прийшло у форматі (time, freq) -> (freq, time)
    if spec.shape[0] == time_frames:
        spec = tf.transpose(spec)
        
    # Скасовуємо логарифм: log1p -> expm1
    magnitude = tf.math.expm1(spec)
    magnitude = tf.maximum(magnitude, 0.0)
    
    # Починаємо з випадкової фази
    random_phase = tf.random.uniform(tf.shape(magnitude), -math.pi, math.pi)
    x_complex = tf.complex(magnitude * tf.cos(random_phase), magnitude * tf.sin(random_phase))
    
    # 128 ітерацій відновлення Гріффіна-Лімма
    for _ in range(128):
        # Переносимо вісь назад для inverse_stft: очікується (time, freq)
        x_complex_transposed = tf.transpose(x_complex)
        
        audio = tf.signal.inverse_stft(
            x_complex_transposed,
            frame_length=WIN_LENGTH,
            frame_step=HOP_LENGTH,
            fft_length=N_FFT
        )
        
        # Отримуємо нову оцінку STFT (time, freq)
        est_stft = tf.signal.stft(
            audio,
            frame_length=WIN_LENGTH,
            frame_step=HOP_LENGTH,
            fft_length=N_FFT
        )
        
        # Транспонуємо STFT у формат (freq, time), щоб вирівняти з magnitude
        est_stft = tf.transpose(est_stft)
        phase = tf.math.angle(est_stft)
        
        # --- ДИНАМІЧНЕ ВИРІВНЮВАННЯ РОЗМІРІВ ФАЗИ ---
        current_freqs = tf.shape(phase)[0]
        current_frames = tf.shape(phase)[1]
        
        # Паддінг, якщо фреймів або частот менше ніж треба (наприклад, 63 замість 64)
        pad_freqs = tf.maximum(0, n_freqs - current_freqs)
        pad_frames = tf.maximum(0, time_frames - current_frames)
        phase = tf.pad(phase, [[0, pad_freqs], [0, pad_frames]])
        
        # Кроп, якщо раптом більше (наприклад, 129 чи 65)
        phase = phase[:n_freqs, :time_frames]
        # ---------------------------------------------
        
        # Тепер розміри ГАРАНТОВАНО ідеально збігаються з magnitude [128, 64]
        x_complex = tf.complex(magnitude * tf.cos(phase), magnitude * tf.sin(phase))
        
    # Фінальний сигнал
    x_complex_final = tf.transpose(x_complex)
    final_audio = tf.signal.inverse_stft(
        x_complex_final,
        frame_length=WIN_LENGTH,
        frame_step=HOP_LENGTH,
        fft_length=N_FFT
    )
    return final_audio

"""
## Data Pipeline
"""
def preprocess_audio(data):
    audio = data["audio"]
    audio = tf.cast(audio, tf.float32) / 32768.0
    audio = audio[:N_SAMPLES]

    pad = tf.maximum(0, N_SAMPLES - tf.shape(audio)[0])
    audio = tf.pad(audio, [[0, pad]])
    audio.set_shape([N_SAMPLES])

    # Амплітудна лінійна спектрограма через STFT (як у колеги)
    stft = tf.signal.stft(
        audio,
        frame_length=WIN_LENGTH,
        frame_step=HOP_LENGTH,
    )
    spectrogram = tf.abs(stft)  # Формат за замовчуванням: (frames, freq_bins)

    # Логарифмування: log1p (як у колеги)
    log_mag = tf.math.log1p(spectrogram)

    # Підганяємо форму тензора під константи (64 фрейми, 128 частот)
    current_frames = tf.shape(log_mag)[0]
    current_freqs = tf.shape(log_mag)[1]

    # Паддінг часу (якщо менше 64 фреймів)
    pad_frames = tf.maximum(0, time_frames - current_frames)
    # Паддінг частоти (якщо раптом менше 128)
    pad_freqs = tf.maximum(0, n_freqs - current_freqs)

    log_mag = tf.pad(log_mag, [[0, pad_frames], [0, pad_freqs]])
    
    # Кропаємо, якщо розміри більші (аналог індексації колеги [:128, :64])
    log_mag = log_mag[:time_frames, :n_freqs]
    
    # Фіксуємо фінальну форму для графу: (64, 128, 1)
    log_mag.set_shape([time_frames, n_freqs])
    log_mag = log_mag[..., tf.newaxis]
    
    return log_mag

def prepare_dataset(split):
    return (
        tfds.load(dataset_name, split=split, shuffle_files=True)
        .map(preprocess_audio, num_parallel_calls=tf.data.AUTOTUNE)
        .cache()
        .repeat(dataset_repetitions)
        .shuffle(10 * batch_size)
        .batch(batch_size, drop_remainder=True)
        .prefetch(buffer_size=tf.data.AUTOTUNE)
    )

train_dataset = prepare_dataset("train[:80%]")
val_dataset = prepare_dataset("train[80%:]")

"""
## Network Architecture
"""
@keras.saving.register_keras_serializable()
def sinusoidal_embedding(x):
    embedding_min_frequency = 1.0
    frequencies = ops.exp(
        ops.linspace(
            ops.log(embedding_min_frequency),
            ops.log(embedding_max_frequency),
            embedding_dims // 2,
        )
    )
    angular_speeds = ops.cast(2.0 * math.pi * frequencies, "float32")
    embeddings = ops.concatenate(
        [ops.sin(angular_speeds * x), ops.cos(angular_speeds * x)], axis=3
    )
    return embeddings

def ResidualBlock(width):
    def apply(x):
        input_width = x.shape[3]
        if input_width == width:
            residual = x
        else:
            residual = layers.Conv2D(width, kernel_size=1)(x)
        x = layers.BatchNormalization(center=False, scale=False)(x)
        x = layers.Conv2D(width, kernel_size=3, padding="same", activation="swish")(x)
        x = layers.Conv2D(width, kernel_size=3, padding="same")(x)
        x = layers.Add()([x, residual])
        return x
    return apply

def DownBlock(width, block_depth):
    def apply(x):
        x, skips = x
        for _ in range(block_depth):
            x = ResidualBlock(width)(x)
            skips.append(x)
        x = layers.AveragePooling2D(pool_size=2)(x)
        return x
    return apply

def UpBlock(width, block_depth):
    def apply(x):
        x, skips = x
        x = layers.UpSampling2D(size=2, interpolation="bilinear")(x)
        for _ in range(block_depth):
            x = layers.Concatenate()([x, skips.pop()])
            x = ResidualBlock(width)(x)
        return x
    return apply

def get_network(image_size, widths, block_depth):
    # Тепер вхідний розмір динамічно адаптовано під (64, 128, 1)
    noisy_images = keras.Input(shape=(time_frames, n_freqs, 1))
    noise_variances = keras.Input(shape=(1, 1, 1))

    e = layers.Lambda(sinusoidal_embedding, output_shape=(1, 1, 32))(noise_variances)
    e = layers.UpSampling2D(size=image_size, interpolation="nearest")(e)

    x = layers.Conv2D(widths[0], kernel_size=1)(noisy_images)
    x = layers.Concatenate()([x, e])

    skips = []
    for width in widths[:-1]:
        x = DownBlock(width, block_depth)([x, skips])

    for _ in range(block_depth):
        x = ResidualBlock(widths[-1])(x)

    for width in reversed(widths[:-1]):
        x = UpBlock(width, block_depth)([x, skips])

    x = layers.Conv2D(1, kernel_size=1, kernel_initializer="zeros")(x)
    return keras.Model([noisy_images, noise_variances], x, name="residual_unet")

"""
## Diffusion Model
"""
@keras.saving.register_keras_serializable()
class DiffusionModel(keras.Model):
    def __init__(self, image_size, widths, block_depth):
        super().__init__()
        self.normalizer = layers.Normalization()
        self.network = get_network(image_size, widths, block_depth)
        self.ema_network = keras.models.clone_model(self.network)

    def call(self, inputs, training=False):
        return self.network(inputs, training=training)

    def compile(self, **kwargs):
        super().compile(**kwargs)
        self.noise_loss_tracker = keras.metrics.Mean(name="n_loss")

    @property
    def metrics(self):
        return [self.noise_loss_tracker]

    def denormalize(self, images):
        weights = self.normalizer.get_weights()
        if len(weights) >= 2:
            mean, variance = weights[0], weights[1]
        else:
            mean, variance = 0.0, 1.0
        images = mean + images * variance**0.5
        return ops.clip(images, 0.0, 12.0)  # Логарифм лінійної спектрограми може перевищувати 1.0

    def diffusion_schedule(self, diffusion_times):
        start_angle = ops.cast(ops.arccos(max_signal_rate), "float32")
        end_angle = ops.cast(ops.arccos(min_signal_rate), "float32")
        diffusion_angles = start_angle + diffusion_times * (end_angle - start_angle)
        return ops.sin(diffusion_angles), ops.cos(diffusion_angles)

    def denoise(self, noisy_images, noise_rates, signal_rates, training):
        network = self.network if training else self.ema_network
        pred_noises = network([noisy_images, noise_rates**2], training=training)
        pred_images = (noisy_images - noise_rates * pred_noises) / signal_rates
        return pred_noises, pred_images

    def reverse_diffusion(self, initial_noise, diffusion_steps):
        num_images = initial_noise.shape[0]
        step_size = 1.0 / diffusion_steps
        next_noisy_images = initial_noise
        for step in range(diffusion_steps):
            noisy_images = next_noisy_images
            diffusion_times = ops.ones((num_images, 1, 1, 1)) - step * step_size
            noise_rates, signal_rates = self.diffusion_schedule(diffusion_times)
            pred_noises, pred_images = self.denoise(noisy_images, noise_rates, signal_rates, training=False)
            next_diffusion_times = diffusion_times - step_size
            next_noise_rates, next_signal_rates = self.diffusion_schedule(next_diffusion_times)
            next_noisy_images = next_signal_rates * pred_images + next_noise_rates * pred_noises
        return pred_images

    def generate(self, num_images, diffusion_steps):
        initial_noise = keras.random.normal(shape=(num_images, time_frames, n_freqs, 1))
        generated_images = self.reverse_diffusion(initial_noise, diffusion_steps)
        return self.denormalize(generated_images)

    def train_step(self, images):
        images = self.normalizer(images, training=True)
        noises = keras.random.normal(shape=(batch_size, time_frames, n_freqs, 1))
        diffusion_times = keras.random.uniform(shape=(batch_size, 1, 1, 1), minval=0.0, maxval=1.0)
        noise_rates, signal_rates = self.diffusion_schedule(diffusion_times)
        noisy_images = signal_rates * images + noise_rates * noises

        with tf.GradientTape() as tape:
            pred_noises, _ = self.denoise(noisy_images, noise_rates, signal_rates, training=True)
            noise_loss = self.loss(noises, pred_noises)

        gradients = tape.gradient(noise_loss, self.network.trainable_weights)
        self.optimizer.apply_gradients(zip(gradients, self.network.trainable_weights))
        self.noise_loss_tracker.update_state(noise_loss)

        for weight, ema_weight in zip(self.network.weights, self.ema_network.weights):
            ema_weight.assign(ema * ema_weight + (1 - ema) * weight)
        return {m.name: m.result() for m in self.metrics}

    def test_step(self, images):
        images = self.normalizer(images, training=False)
        noises = keras.random.normal(shape=(batch_size, time_frames, n_freqs, 1))
        diffusion_times = keras.random.uniform(shape=(batch_size, 1, 1, 1), minval=0.0, maxval=1.0)
        noise_rates, signal_rates = self.diffusion_schedule(diffusion_times)
        noisy_images = signal_rates * images + noise_rates * noises
        pred_noises, _ = self.denoise(noisy_images, noise_rates, signal_rates, training=False)
        self.noise_loss_tracker.update_state(self.loss(noises, pred_noises))
        return {m.name: m.result() for m in self.metrics}

    def plot_images(self, epoch=None, logs=None, num_rows=3, num_cols=6):
        generated_images = self.generate(num_images=num_rows * num_cols, diffusion_steps=plot_diffusion_steps)
        plt.figure(figsize=(num_cols * 2.0, num_rows * 2.0))
        for row in range(num_rows):
            for col in range(num_cols):
                index = row * num_cols + col
                plt.subplot(num_rows, num_cols, index + 1)
                # Малюємо транспоновано, щоб візуально час був по горизонталі
                plt.imshow(np.transpose(generated_images[index, :, :, 0]), aspect="auto", origin="lower", cmap="viridis")
                plt.axis("off")
        plt.tight_layout()
        plt.savefig(f"results/epoch_{epoch+1}_spectrograms.png" if epoch is not None else "results/generated_spectrograms.png")
        plt.close()

"""
## Callbacks for Audio Logging
"""
class AudioLoggerCallback(keras.callbacks.Callback):
    def __init__(self, sample_batch, save_dir="results"):
        super().__init__()
        self.sample_batch = sample_batch
        self.save_dir = save_dir
        
    def on_epoch_end(self, epoch, logs=None):
        real_mel = self.sample_batch[0:1] 
        normalized_mel = self.model.normalizer(real_mel, training=False)
        noise = keras.random.normal(shape=normalized_mel.shape)
        t = ops.ones((1, 1, 1, 1)) * 0.5
        noise_rates, signal_rates = self.model.diffusion_schedule(t)
        noisy_mel = signal_rates * normalized_mel + noise_rates * noise
        
        noisy_mel_denorm = self.model.denormalize(noisy_mel)
        noisy_audio = log_spectrogram_to_audio(noisy_mel_denorm).numpy()
        noisy_audio = noisy_audio / (np.max(np.abs(noisy_audio)) + 1e-6)
        
        wavfile.write(
            f"{self.save_dir}/noisy_epoch_{epoch+1}.wav", 
            SAMPLE_RATE, 
            (noisy_audio * 32767).astype(np.int16)
        )

"""
## Training Execution
"""
if __name__ == "__main__":
    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    # Передаємо кортеж розмірів вхідного зображення (64, 128)
    model = DiffusionModel((time_frames, n_freqs), widths, block_depth)
    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=learning_rate, weight_decay=weight_decay),
        loss=tf.keras.losses.MeanSquaredError(),
    )

    checkpoint_path = "checkpoints/diffusion_model.weights.h5"
    checkpoint_callback = keras.callbacks.ModelCheckpoint(
        filepath=checkpoint_path, save_weights_only=True,
        monitor="val_n_loss", mode="min", save_best_only=True, verbose=1,
    )

    model.normalizer.adapt(train_dataset)

    # Прогрів стану Keras моделі перед навчанням
    dummy_images = keras.random.normal(shape=(batch_size, time_frames, n_freqs, 1))
    dummy_variances = keras.random.uniform(shape=(batch_size, 1, 1, 1))
    _ = model([dummy_images, dummy_variances])

    sample_batch = next(iter(train_dataset.take(1)))
    audio_logger = AudioLoggerCallback(sample_batch)

    history = model.fit(
        train_dataset,
        epochs=num_epochs,
        validation_data=val_dataset,
        callbacks=[
            keras.callbacks.LambdaCallback(on_epoch_end=model.plot_images),
            audio_logger,
            checkpoint_callback,
        ],
    )

    # Тепер модель побудована коректно, її можна зберегти повністю
    model.save("checkpoints/final_model.keras")
