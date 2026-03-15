import torchaudio as ta
import torch
from chatterbox.tts import ChatterboxTTS
from chatterbox.mtl_tts import ChatterboxMultilingualTTS
import soundfile as sf

# Saving function
def save_audio_as_tensor(t: torch.Tensor, filename: str, sr: int):
    sample_rate = sr
    # sample_rate = 22050

    # Convert to numpy
    audio_np = t.detach().cpu().numpy()

    # If shape is (channels, samples), transpose
    if audio_np.ndim == 2:
        audio_np = audio_np.T
    sf.write(filename, audio_np, sample_rate)

# Automatically detect the best available device
if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"

print(f"Using device: {device}")

model = ChatterboxTTS.from_pretrained(device=device)

text = "Ezreal and Jinx teamed up with Ahri, Yasuo, and Teemo to take down the enemy's Nexus in an epic late-game pentakill."
# wav = model.generate(text)
# save_audio_as_tensor(wav, "test-1.wav", model.sr)
# ta.save("test-1.wav", wav, model.sr)

multilingual_model = ChatterboxMultilingualTTS.from_pretrained(device=device)
text = "Bonjour, comment ça va? Ceci est le modèle de synthèse vocale multilingue Chatterbox, il prend en charge 23 langues."
wav = multilingual_model.generate(text, language_id="fr")
save_audio_as_tensor(wav, "test-2.wav", multilingual_model.sr)
# ta.save("test-2.wav", wav, multilingual_model.sr)


# If you want to synthesize with a different voice, specify the audio prompt
# AUDIO_PROMPT_PATH = "YOUR_FILE.wav"
# wav = model.generate(text, audio_prompt_path=AUDIO_PROMPT_PATH)
# ta.save("test-3.wav", wav, model.sr)
