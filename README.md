# CourtSight v0.1 — lokale detectie

Eerste experiment: een voetbalfragment analyseren met YOLO11n en ByteTrack. Nog geen gebeurtenisherkenning, audio, live stream of app.

## Windows (PowerShell / VS Code)

Installeer Python 3.11 (64-bit) en een recente NVIDIA-driver. Open deze map in VS Code en open Terminal > New Terminal. De volgende commando's gebruiken de virtuele omgeving direct, zonder PowerShell-activatie.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available())"
```

De laatste regel moet True tonen voor GPU-gebruik. Als CUDA-installatie niet lukt, gebruik de officiële PyTorch installatiekeuze: https://pytorch.org/get-started/locally/ (Windows, Pip, Python, een CUDA-versie die je driver ondersteunt). De code kan ook op CPU draaien, maar trager. Internet is nodig voor installatie en de eerste download van YOLO11n-gewichten; daarna kan verwerking lokaal zonder API.

## Testen

Plaats een MP4-fragment (bij voorkeur 20–60 seconden, vaste camera, liefst 1080p of hoger) in `videos/match.mp4`. Gebruik beeldmateriaal waarvoor je toestemming hebt, zeker bij jeugdvoetbal.

```powershell
.\.venv\Scripts\python.exe detect.py --show
```

Druk Q in het videovenster om te stoppen. Zonder `--show` wordt alleen naar bestanden geschreven. De preview speelt af op de verwerkingssnelheid, niet noodzakelijk in real time.

Uitvoer: `output/match_tracked.mp4` (zonder originele audio), `output/match_detections.csv` (detecties en track-ID's). De terminal toont verwerkingssnelheid en het aandeel frames met een gerapporteerde bal. Dat laatste is geen nauwkeurigheidsmeting.

## Vergelijk twee instellingen

```powershell
.\.venv\Scripts\python.exe detect.py --imgsz 1280 --output output_1280
```

Een hogere resolutie kan helpen bij kleine ballen, maar kost snelheid en VRAM. Bij onvoldoende VRAM: probeer `--imgsz 640`. Gebruik `--video "videos/ander_fragment.mp4"` voor andere clips. Standaard wordt de GPU gekozen als CUDA beschikbaar is.

## Beperkingen

De algemene COCO-gewichten herkennen personen (ook scheidsrechters en toeschouwers) en sportballen. Ze onderscheiden geen teams of voetbalgebeurtenissen. Track-ID's kunnen wisselen. Kleine of verborgen ballen kunnen worden gemist. Controleer het resultaat visueel voordat je gebeurtenislogica toevoegt. Voor een volgende versie kunnen we voetbal-specifieke gewichten testen. De code is niet getest met jouw voetbalfragment of GPU. Er is geen model of video meegeleverd.
