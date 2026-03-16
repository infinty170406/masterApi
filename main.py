from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
from datetime import timedelta
from deep_translator import GoogleTranslator
import whisper
import os
import shutil
import yt_dlp
import subprocess

app = FastAPI(title="Master API - IA Multimédia")

print("Chargement du modèle Whisper...")
model = whisper.load_model("base", device="cpu")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SUBTITLES_DIR = os.path.join(BASE_DIR, "subtitles")
os.makedirs(SUBTITLES_DIR, exist_ok=True)

def format_timestamp(seconds: float):
    td = timedelta(seconds=seconds)
    total_seconds = int(td.total_seconds())
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    secs = total_seconds % 60
    millis = int((seconds - int(seconds)) * 1000)
    return f"{hours:02}:{minutes:02}:{secs:02},{millis:03}"

@app.post("/transcribe-pro")
async def transcribe_audio_pro(
    file: UploadFile = File(...), 
    task: str = "transcribe", 
    target_lang: str = "fr"
):
    base_name = os.path.splitext(file.filename)[0]
    temp_input = os.path.join(BASE_DIR, f"raw_{file.filename}")
    srt_path = os.path.join(SUBTITLES_DIR, f"{base_name}.srt")
    
    try:
        with open(temp_input, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        print("Transcription Whisper en cours...")
        result = model.transcribe(temp_input)
        segments = result.get("segments", [])

        print(f"Génération du SRT (Task: {task})...")
        translator = GoogleTranslator(source='auto', target=target_lang)
        srt_lines = []

        for i, segment in enumerate(segments, start=1):
            start = format_timestamp(segment['start'])
            end = format_timestamp(segment['end'])
            original_text = segment['text'].strip()
            
            final_text = original_text
            
            if task == "translate" and original_text:
                try:
                    translated = translator.translate(original_text)
                    if translated:
                        final_text = translated
                except Exception as e:
                    print(f"Erreur de traduction segment {i}, on garde l'original : {e}")
            
            srt_lines.append(f"{i}\n{start} --> {end}\n{final_text}\n\n")

       
        content_to_write = "".join(srt_lines)
        if not content_to_write:
             content_to_write = f"1\n00:00:00,000 --> 00:00:05,000\n{result['text']}"

        with open(srt_path, "w", encoding="utf-8") as f:
            f.write(content_to_write)
            f.flush()
            os.fsync(f.fileno())

        return {
            "status": "success",
            "srt_file": f"{base_name}.srt",
            "detected_language": result.get("language"),
            "translation_attempted": task == "translate"
        }

    except Exception as e:
        print(f"ERREUR GÉNÉRALE : {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if os.path.exists(temp_input):
            os.remove(temp_input)

#ROUTE 2 : LISTER LES SOUS-TITRES
@app.get("/subtitles")
async def list_subtitles():
    files = [f for f in os.listdir(SUBTITLES_DIR) if f.endswith(".srt")]
    return {"available_subtitles": files}

# ROUTE 3 : TÉLÉCHARGER UN SRT
@app.get("/subtitles/download/{filename}")
async def download_subtitle(filename: str):
    file_path = os.path.join(SUBTITLES_DIR, filename)
    if os.path.exists(file_path):
        return FileResponse(file_path, media_type='text/plain', filename=filename)
    raise HTTPException(status_code=404, detail="Fichier non trouvé.")

#ROUTE 4 : TRANSCRIPTION DE LIEN YOUTUBE
@app.post("/transcribe-youtube")
async def transcribe_youtube(url: str):
    output_filename = "yt_download"
    ydl_opts = {
        'format': 'bestaudio/best', 
        'postprocessors': [{'key': 'FFmpegExtractAudio','preferredcodec': 'mp3','preferredquality': '192'}], 
        'outtmpl': output_filename, 
        'quiet': True
    }
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([url])
        result = model.transcribe(f"{output_filename}.mp3")
        return {"type": "youtube_link", "url": url, "transcription": result["text"]}
    finally:
        if os.path.exists(f"{output_filename}.mp3"): os.remove(f"{output_filename}.mp3")

# ROUTE 5 : SÉPARATION VOIX / MUSIQUE
@app.post("/separate")
async def separate_audio(file: UploadFile = File(...)):
    temp_path = f"sep_{file.filename}"
    output_dir = "separated"
    try:
        with open(temp_path, "wb") as buffer: 
            shutil.copyfileobj(file.file, buffer)
        subprocess.run(["demucs", "-d", "cpu", temp_path, "-o", output_dir], check=True)
        vocals_path = os.path.join(output_dir, "htdemucs", os.path.splitext(temp_path)[0], "vocals.wav")
        return FileResponse(vocals_path, media_type='audio/wav', filename=f"vocals_{file.filename}.wav")
    finally:
        if os.path.exists(temp_path): os.remove(temp_path)

#  ROUTE 6 : YOUTUBE VERS VOIX ISOLÉE
@app.post("/youtube-to-vocals")
async def youtube_to_vocals(url: str):
    output_filename = "yt_sep_input"
    output_dir = "separated"
    ydl_opts = {
        'format': 'bestaudio/best', 
        'postprocessors': [{'key': 'FFmpegExtractAudio','preferredcodec': 'wav'}], 
        'outtmpl': output_filename, 
        'quiet': True
    }
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl: 
            ydl.download([url])
        input_audio = f"{output_filename}.wav"
        subprocess.run(["demucs", "-d", "cpu", "--two-stems=vocals", input_audio, "-o", output_dir], check=True)
        vocals_path = os.path.join(output_dir, "htdemucs", output_filename, "vocals.wav")
        return FileResponse(vocals_path, media_type='audio/wav', filename="youtube_vocals.wav")
    finally:
        if os.path.exists(f"{output_filename}.wav"): os.remove(f"{output_filename}.wav")

@app.get("/")
def home():
    return {"message": "Master API IA Multimédia est prête !"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)