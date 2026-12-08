# Hand Volume Control

Control Windows master volume with the distance between your thumb and index finger. The app uses your webcam to track one hand and displays the detected hand, current volume, and target volume.

## Features

- Adjusts the Windows default audio output volume in real time.
- Uses hand landmarks to map the thumb-to-index-finger gap to volume.
- Smooths volume changes to reduce jitter.
- Lets you calibrate closed and fully open hand positions.
- Processes camera frames locally; it does not save or upload them.

## Requirements

- Windows 10 or later (volume control uses the Windows audio API).
- Python 3.10–3.12.
- A webcam.

## Setup

Open PowerShell in this project folder and run:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell prevents environment activation, either allow activation for your user according to Microsoft's PowerShell documentation or run the venv's Python directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run

```powershell
python volume_recognizer.py
```

Allow webcam access if Windows asks. Keep your hand visible in the camera view and use the on-screen feedback.

## Controls

| Key | Action |
| --- | --- |
| `C` | Save the current hand position as the closed-fingers calibration point. |
| `O` | Save the current hand position as the fully-open calibration point. |
| `Esc` | Close the app and release the camera. |

Calibrate with your hand visible: press `C` with your fingers close together, then press `O` with them spread apart. Calibration lasts only for the current run.

## Troubleshooting

- **Camera does not open:** Close other apps that may be using it and check Windows camera privacy settings.
- **Volume does not change:** This app currently supports Windows only and controls the default audio output device.
- **Hand tracking does not start:** Confirm that `hand_landmarker.task` is present beside `volume_recognizer.py`, then reinstall the dependencies.
- **Tracking is unstable:** Improve lighting, keep your hand inside the camera view, and recalibrate.

## Project files

- `volume_recognizer.py` — application.
- `hand_landmarker.task` — MediaPipe hand-tracking model asset required at runtime.
- `requirements.txt` — Python dependencies.

## License

No license is included. Add a license that you have the right to use before granting others permission to reuse or distribute this project.
