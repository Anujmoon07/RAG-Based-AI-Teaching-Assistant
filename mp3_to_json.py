import whisper
import torch
import os
import json

# 1. Device check
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# 2. Load model
model = whisper.load_model("base", device=device)

# 3. Read audio files
audio_files = os.listdir("audios")

# Create output folder if not exists
os.makedirs("jsons", exist_ok=True)

for file in audio_files:
    full_path = os.path.join("audios", file)

    if not os.path.exists(full_path):
        print(f"Error: Could not find file at {full_path}")
        continue

    print(f"Transcribing: {file}")

    # Remove extension for naming
    number = os.path.splitext(file)[0]

    result = model.transcribe(
        audio=full_path,
        language="en",
        fp16=False
    )

    chunks = []
    for segment in result["segments"]:
        chunks.append({
            "number": number,
            "start": segment["start"],
            "end": segment["end"],
            "text": segment["text"]
        })

    # Correct dictionary format
    chunks_with_metadata = {
        "chunks": chunks,
        "full_text": result["text"]
    }

    # Save JSON
    output_file = f"jsons/{number}.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(chunks_with_metadata, f, indent=4)

    print(f"Saved: {output_file}")