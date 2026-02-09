# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "torch>=2.10.0",
# ]
# ///
import torch
import numpy as np
import sounddevice as sd
import tempfile
import os
import gigaam  
import soundfile as sf

torch.set_num_threads(1)
model_vad, utils = torch.hub.load(repo_or_dir='snakers4/silero-vad', model='silero_vad')
(get_speech_timestamps, _, _, _, _) = utils

print("Press any key to start recording")
input()

# Потоковая запись
sample_rate = 48000
blocksize = 8000
audio_buffer = []

def callback(indata, frames, time, status):
    if status: print(status)
    audio_buffer.append(indata.copy())

with sd.InputStream(samplerate=sample_rate, channels=1, dtype=np.float32, blocksize=blocksize, callback=callback):
    print("Press any key to stop recording")
    input()

waveform = np.concatenate(audio_buffer, axis=0).squeeze()
waveform /= np.max(np.abs(waveform))

speech_ts = get_speech_timestamps(
    waveform,
    model_vad,
    sampling_rate=sample_rate,
    threshold=0.2,              
    min_silence_duration_ms=250, 
    min_speech_duration_ms=100,
    speech_pad_ms=400,          
    window_size_samples=512,
    return_seconds=False )


sf.write("debug_full.wav", waveform, sample_rate)

model = gigaam.load_model("ctc")  

print(speech_ts)
valid_segments = []
for ts in speech_ts:
    start_sample = max(0, int(ts['start'] ))
    end_sample = min(len(waveform), int(ts['end']))
    print(start_sample)
    print(end_sample)
    seg_len = end_sample - start_sample
    
    if seg_len >= 160:  # Сплит по коротким пустым сегментам > 1 сек (?)
        valid_segments.append((ts, start_sample, end_sample))
        print(f"OK сегмент: {ts['start']:.2f}-{ts['end']:.2f}s ({seg_len/16000:.2f}s)")

print(f"Валидных сегментов: {len(valid_segments)}")
result = []
if not valid_segments:
    seg_file = tempfile.NamedTemporaryFile(suffix='_full.wav', delete=False)
    seg_audio = waveform.copy().astype(np.float32)
    sf.write(seg_file.name, seg_audio, sample_rate)
    result.append(model.transcribe(seg_file.name))
    
else:
    for i, (ts, start, end) in enumerate(valid_segments):
        seg_audio = waveform[start:end].copy()
        if len(seg_audio) < 160:
            print(f"Пропуск слишком короткого: {len(seg_audio)} сэмплов")
            continue
            
        seg_file = tempfile.NamedTemporaryFile(suffix=f'_s{i}.wav', delete=False)
        seg_int16 = (seg_audio * 32767).astype(np.int16)
        sf.write(seg_file.name, seg_int16, sample_rate, subtype='PCM_16')

        info = sf.info(seg_file.name)
        if info.frames == 0:
            continue
            
        result.append(model.transcribe(seg_file.name))
        
print("Full transcript:", result)