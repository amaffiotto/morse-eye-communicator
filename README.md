# Morse Code Eye Tracking Translator

A hands-free communication tool that translates eye blinks into Morse code and synthetic speech using real-time computer vision.

## How it Works

The system uses **MediaPipe FaceMesh** to track 468 3D facial landmarks.

* **Blink Detection:** Uses the **Eye Aspect Ratio (EAR)** to measure the distance between eyelids.
* **Gaze Gating:** Uses **Iris Tracking** to ensure input only registers when the user is looking at the camera.
* **Feedback:** Provides a real-time OpenCV dashboard, audio beeps for input confirmation, and macOS native text-to-speech.

## Controls & Timing

| Action | Physical Input | Result |
| --- | --- | --- |
| **Dot (`.`)** | Blink < 300ms | Adds dot to buffer |
| **Dash (`-`)** | Blink > 600ms | Adds dash to buffer |
| **Next Letter** | 1s Idle (Eyes Open) | Decodes buffer to text |
| **Next Word** | 5s Idle (Eyes Open) | Speaks word via TTS |
| **Delete** | 8+ Dots / Backspace | Removes last character |
| **Read All** | Spacebar | Speaks full sentence |
| **Power** | Hold Eyes Closed (3s) | Toggle ACTIVE/INACTIVE |

## Installation

**Requirements:** Python 3.11+, macOS (for TTS), and a webcam.

1. **Install dependencies:**
```bash
pip install -r requirements.txt

```


2. **Ensure model exists:** `face_landmarker.task` must be in the project root.
3. **Run:**
```bash
python3 main.py

```



## Technical Stack

* **OpenCV:** UI Rendering and webcam feed.
* **MediaPipe:** Landmark and Iris tracking.
* **NumPy / Sounddevice:** Sine-wave audio feedback.
* **Subprocess:** macOS `say` for speech output.

  
---

*Created by Andrea Maffiotto.*
