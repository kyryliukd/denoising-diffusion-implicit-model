# Denoising Diffusion Model for Audio Spectrograms

This project implements a denoising diffusion model for audio data using TensorFlow and Keras. The pipeline converts audio into log-magnitude spectrograms, trains a diffusion-based UNet model on those spectrograms, and reconstructs audio from generated spectrograms.

## What this project does

- Loads the `spoken_digit` dataset from TensorFlow Datasets
- Preprocesses audio into STFT-based spectrograms
- Trains a diffusion model to denoise and reconstruct spectrogram representations
- Saves checkpoints and generated audio/spectrogram outputs
- Supports training, fine-tuning, and inference scripts

## Project files

- `train_diffusion_model.py` — main training script
- `finetune_diffusion_model.py` — continuation of training from existing weights
- `infer_audio_diffusion.py` — inference/demo generation pipeline
- `demo_denoising_pipeline.py` — additional demo for noisy-to-clean reconstruction
- `checkpoints/` — saved weights and final model artifacts
- `results/` — generated plots, audio outputs, and logs
- `inference/` — generated inference examples (if created by the scripts)

## Requirements

Install the following Python packages:

```bash
pip install tensorflow tensorflow-datasets scipy matplotlib numpy
```

For Keras 3 with TensorFlow backend, the scripts are already configured to use:

```python
os.environ["KERAS_BACKEND"] = "tensorflow"
```

## Training

Run the training script from the project root:

```bash
python train_diffusion_model.py
```

This will:

- prepare the dataset
- train the diffusion model for the configured number of epochs
- save weights to `checkpoints/diffusion_model.weights.h5`
- save a final model to `checkpoints/final_model.keras`
- generate visual outputs in `results/`

## Fine-tuning

To continue training from existing weights:

```bash
python finetune_diffusion_model.py
```

This script loads the checkpoint from `checkpoints/diffusion_model.weights.h5` and continues training with additional epochs.

## Inference / generation

To run inference and generate reconstructed audio samples:

```bash
python infer_audio_diffusion.py
```

Or for the additional demo-style pipeline:

```bash
python demo_denoising_pipeline.py
```

These scripts will create output files such as:

- WAV audio files
- comparison plots
- generated spectrogram visualizations

## Output folders

- `checkpoints/` — model weights and serialized model
- `results/` — training visualizations and generated result artifacts
- `inference/` — inference outputs such as noisy/restored audio samples

## Notes

- The scripts assume that the project is launched from the repository root.
- Some scripts expect a specific checkpoint file name, such as `diffusion_model_178.weights.h5`.
- If you want to use a different checkpoint, update the `checkpoint_path` variable inside the script.
- The model works with spectrogram tensors of shape `(64, 128, 1)`.

## Suggested workflow

1. Run `train_diffusion_model.py`
2. Review generated checkpoints and plots
3. Run `finetune_diffusion_model.py` if you want more training
4. Use `infer_audio_diffusion.py` or `demo_denoising_pipeline.py` for inference

## License

This project is intended for educational and research purposes.
