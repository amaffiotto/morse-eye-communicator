import cv2
import mediapipe as mp
import numpy as np
import sounddevice as sd
import subprocess
import time
import threading
import math
import os

EAR_THRESHOLD = 0.21
SHORT_BLINK_MAX = 0.3
LONG_BLINK_MIN = 0.6
LETTER_PAUSE = 1.0
WORD_PAUSE = 5.0
ACTIVATION_HOLD = 3.0
GAZE_TOLERANCE = 0.15

LEFT_IRIS_CENTER = 468
RIGHT_IRIS_CENTER = 473
LEFT_EYE_INNER = 133
LEFT_EYE_OUTER = 33
RIGHT_EYE_INNER = 362
RIGHT_EYE_OUTER = 263

MORSE_TABLE = {
    "A": ".-", "B": "-...", "C": "-.-.", "D": "-..", "E": ".",
    "F": "..-.", "G": "--.", "H": "....", "I": "..", "J": ".---",
    "K": "-.-", "L": ".-..", "M": "--", "N": "-.", "O": "---",
    "P": ".--.", "Q": "--.-", "R": ".-.", "S": "...", "T": "-",
    "U": "..-", "V": "...-", "W": ".--", "X": "-..-", "Y": "-.--",
    "Z": "--..", "0": "-----", "1": ".----", "2": "..---",
    "3": "...--", "4": "....-", "5": ".....", "6": "-....",
    "7": "--...", "8": "---..", "9": "----."
}

REVERSE_MORSE = {v: k for k, v in MORSE_TABLE.items()}

WINDOW_WIDTH = 1400
WINDOW_HEIGHT = 750
LEFT_W = 420
CENTER_W = 520
RIGHT_W = WINDOW_WIDTH - LEFT_W - CENTER_W
CAM_H = 340

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "face_landmarker.task")


def compute_ear(landmarks, eye_indices, w, h):
    pts = [(landmarks[i].x * w, landmarks[i].y * h) for i in eye_indices]
    v1 = math.dist(pts[1], pts[5])
    v2 = math.dist(pts[2], pts[4])
    hor = math.dist(pts[0], pts[3])
    if hor == 0:
        return 0.3
    return (v1 + v2) / (2.0 * hor)


def is_looking_at_camera(landmarks, w, h):
    li = landmarks[LEFT_IRIS_CENTER]
    lo = landmarks[LEFT_EYE_OUTER]
    lin = landmarks[LEFT_EYE_INNER]
    left_dist = math.dist((lo.x * w, lo.y * h), (lin.x * w, lin.y * h))
    if left_dist == 0:
        return False
    left_ratio = math.dist((lo.x * w, lo.y * h), (li.x * w, li.y * h)) / left_dist

    ri = landmarks[RIGHT_IRIS_CENTER]
    ro = landmarks[RIGHT_EYE_OUTER]
    rin = landmarks[RIGHT_EYE_INNER]
    right_dist = math.dist((ro.x * w, ro.y * h), (rin.x * w, rin.y * h))
    if right_dist == 0:
        return False
    right_ratio = math.dist((ro.x * w, ro.y * h), (ri.x * w, ri.y * h)) / right_dist

    avg_ratio = (left_ratio + right_ratio) / 2.0
    return abs(avg_ratio - 0.5) < GAZE_TOLERANCE


def play_beep_async(freq=800, duration=0.08, volume=0.3):
    def _play():
        try:
            sample_rate = 44100
            t = np.linspace(0, duration, int(sample_rate * duration), False)
            wave = (volume * np.sin(2 * np.pi * freq * t)).astype(np.float32)
            fade_len = int(sample_rate * 0.005)
            if fade_len > 0 and len(wave) > 2 * fade_len:
                wave[:fade_len] *= np.linspace(0, 1, fade_len, dtype=np.float32)
                wave[-fade_len:] *= np.linspace(1, 0, fade_len, dtype=np.float32)
            sd.play(wave, sample_rate)
            sd.wait()
        except Exception:
            pass
    threading.Thread(target=_play, daemon=True).start()


def speak_word(word):
    def _speak():
        try:
            subprocess.run(["say", word], timeout=10)
        except Exception:
            pass
    threading.Thread(target=_speak, daemon=True).start()


def draw_text(img, text, pos, font_scale=0.5, color=(255, 255, 255), thickness=1):
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness, cv2.LINE_AA)


def draw_wrapped_text(img, text, x, y, max_w, font_scale=0.6, color=(255, 255, 255), thickness=1, line_h=28):
    words = text.split(" ")
    line = ""
    cy = y
    for word in words:
        test = (line + " " + word).strip()
        (tw, _), _ = cv2.getTextSize(test, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        if tw > max_w and line:
            draw_text(img, line, (x, cy), font_scale, color, thickness)
            cy += line_h
            line = word
        else:
            line = test
    if line:
        draw_text(img, line, (x, cy), font_scale, color, thickness)
    return cy + line_h


def draw_left_panel(frame, cam_frame, active, hold_progress):
    frame[0:CAM_H, 0:LEFT_W] = (30, 30, 30)
    resized = cv2.resize(cam_frame, (LEFT_W - 20, CAM_H - 20))
    frame[10:10 + resized.shape[0], 10:10 + resized.shape[1]] = resized

    y_base = CAM_H + 20
    if active:
        draw_text(frame, "ACTIVE", (100, y_base + 40), 1.8, (0, 220, 0), 3)
    else:
        draw_text(frame, "INACTIVE", (70, y_base + 40), 1.8, (0, 0, 220), 3)

    bar_x, bar_y = 20, y_base + 70
    bar_w, bar_h = LEFT_W - 40, 30
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (80, 80, 80), -1)
    fill_w = int(bar_w * min(hold_progress, 1.0))
    if fill_w > 0:
        bar_color = (0, 200, 255) if not active else (0, 100, 255)
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), bar_color, -1)
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (150, 150, 150), 1)
    pct_text = f"{min(hold_progress * 100, 100):.0f}%"
    draw_text(frame, pct_text, (bar_x + bar_w // 2 - 20, bar_y + 22), 0.6, (255, 255, 255), 1)

    draw_text(frame, "Hold 3s to toggle", (bar_x + 10, bar_y + bar_h + 25), 0.45, (160, 160, 160), 1)


def draw_center_panel(frame, morse_buffer, last_letter, sentence, active, blink_on):
    x0 = LEFT_W
    cv2.rectangle(frame, (x0, 0), (x0 + CENTER_W, WINDOW_HEIGHT), (40, 40, 40), -1)
    cv2.line(frame, (x0, 0), (x0, WINDOW_HEIGHT), (80, 80, 80), 1)

    draw_text(frame, "MORSE INPUT", (x0 + 160, 35), 0.7, (200, 200, 200), 2)

    morse_display = " ".join(morse_buffer) if morse_buffer else ""
    draw_text(frame, morse_display, (x0 + 30, 90), 1.2, (0, 255, 255), 2)

    if last_letter:
        draw_text(frame, last_letter, (x0 + 200, 200), 3.0, (0, 255, 100), 4)
        morse_of_letter = MORSE_TABLE.get(last_letter, "")
        draw_text(frame, morse_of_letter, (x0 + 180, 240), 0.7, (180, 180, 180), 1)

    draw_text(frame, "SENTENCE:", (x0 + 20, 290), 0.55, (180, 180, 180), 1)
    cv2.rectangle(frame, (x0 + 10, 300), (x0 + CENTER_W - 10, 550), (30, 30, 30), -1)
    cv2.rectangle(frame, (x0 + 10, 300), (x0 + CENTER_W - 10, 550), (80, 80, 80), 1)
    end_y = draw_wrapped_text(frame, sentence if sentence else "", x0 + 20, 330, CENTER_W - 50, 0.7, (255, 255, 255), 2, 32)

    if active and blink_on:
        cursor_x = x0 + 20
        if sentence:
            last_line_text = sentence.split("\n")[-1] if "\n" in sentence else sentence
            words = last_line_text.split(" ")
            recon = ""
            for w in words:
                test = (recon + " " + w).strip()
                (tw, _), _ = cv2.getTextSize(test, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                if tw > CENTER_W - 50 and recon:
                    recon = w
                else:
                    recon = test
            (tw, _), _ = cv2.getTextSize(recon, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            cursor_x = x0 + 20 + tw + 5
        cv2.rectangle(frame, (cursor_x, end_y - 20), (cursor_x + 12, end_y), (0, 255, 0), -1)

    if not active:
        overlay = frame[300:550, x0 + 10:x0 + CENTER_W - 10].copy()
        dark = np.zeros_like(overlay)
        cv2.addWeighted(overlay, 0.4, dark, 0.6, 0, overlay)
        frame[300:550, x0 + 10:x0 + CENTER_W - 10] = overlay
        draw_text(frame, "System Inactive", (x0 + 140, 435), 0.8, (100, 100, 100), 2)

    draw_text(frame, "EAR-based blink detection | macOS TTS", (x0 + 70, WINDOW_HEIGHT - 20), 0.4, (100, 100, 100), 1)


def draw_right_panel(frame, last_letter):
    x0 = LEFT_W + CENTER_W
    cv2.rectangle(frame, (x0, 0), (WINDOW_WIDTH, WINDOW_HEIGHT), (35, 35, 35), -1)
    cv2.line(frame, (x0, 0), (x0, WINDOW_HEIGHT), (80, 80, 80), 1)

    draw_text(frame, "MORSE CODE", (x0 + 120, 30), 0.7, (200, 200, 200), 2)

    letters = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    digits = list("0123456789")
    all_chars = letters + digits
    col1 = all_chars[:18]
    col2 = all_chars[18:]

    y_start = 55
    row_h = 22
    for i, ch in enumerate(col1):
        y = y_start + i * row_h
        color = (255, 255, 255)
        if ch == last_letter:
            cv2.rectangle(frame, (x0 + 5, y - 14), (x0 + RIGHT_W // 2, y + 6), (0, 120, 0), -1)
            color = (0, 255, 100)
        draw_text(frame, f"{ch}  {MORSE_TABLE[ch]}", (x0 + 15, y), 0.42, color, 1)

    for i, ch in enumerate(col2):
        y = y_start + i * row_h
        color = (255, 255, 255)
        if ch == last_letter:
            cv2.rectangle(frame, (x0 + RIGHT_W // 2, y - 14), (x0 + RIGHT_W - 5, y + 6), (0, 120, 0), -1)
            color = (0, 255, 100)
        draw_text(frame, f"{ch}  {MORSE_TABLE[ch]}", (x0 + RIGHT_W // 2 + 10, y), 0.42, color, 1)

    inst_y = y_start + 18 * row_h + 20
    cv2.line(frame, (x0 + 10, inst_y - 10), (x0 + RIGHT_W - 10, inst_y - 10), (80, 80, 80), 1)
    draw_text(frame, "HOW TO USE", (x0 + 120, inst_y + 15), 0.6, (200, 200, 200), 2)

    instructions = [
        "Look at camera to input",
        "Short blink -> dot (.)",
        "Long blink  -> dash (-)",
        "Pause 1s    -> next letter",
        "Pause 5s    -> next word",
        "             (spoken aloud)",
        "8+ dots     -> delete char",
        "Backspace   -> delete char",
        "Space       -> read sentence",
        "Hold 3s     -> activate /",
        "             deactivate",
    ]
    for i, line in enumerate(instructions):
        draw_text(frame, line, (x0 + 20, inst_y + 45 + i * 24), 0.42, (180, 220, 255), 1)


def main():
    BaseOptions = mp.tasks.BaseOptions
    FaceLandmarker = mp.tasks.vision.FaceLandmarker
    FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
    VisionRunningMode = mp.tasks.vision.RunningMode

    options = FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=VisionRunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open camera")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    active = False
    morse_buffer = []
    last_letter = ""
    sentence = ""
    current_word = ""

    eyes_closed = False
    eyes_closed_start = 0.0
    eyes_open_start = time.time()
    blink_start = 0.0
    hold_progress = 0.0

    word_pause_notified = False

    blink_cursor_timer = time.time()
    frame_timestamp_ms = 0

    with FaceLandmarker.create_from_options(options) as landmarker:
        while True:
            ret, cam_frame = cap.read()
            if not ret:
                break

            cam_frame = cv2.flip(cam_frame, 1)
            rgb = cv2.cvtColor(cam_frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            result = landmarker.detect_for_video(mp_image, frame_timestamp_ms)
            frame_timestamp_ms += 33

            h_cam, w_cam, _ = cam_frame.shape
            ear = 0.3
            ear_l = 0.3
            ear_r = 0.3
            looking = False

            if result.face_landmarks:
                lm = result.face_landmarks[0]
                ear_l = compute_ear(lm, LEFT_EYE, w_cam, h_cam)
                ear_r = compute_ear(lm, RIGHT_EYE, w_cam, h_cam)
                ear = (ear_l + ear_r) / 2.0
                looking = is_looking_at_camera(lm, w_cam, h_cam)

                for idx in LEFT_EYE + RIGHT_EYE:
                    px = int(lm[idx].x * w_cam)
                    py = int(lm[idx].y * h_cam)
                    cv2.circle(cam_frame, (px, py), 1, (0, 255, 0), -1)

            now = time.time()
            currently_closed = ear < EAR_THRESHOLD and looking

            if currently_closed and not eyes_closed:
                eyes_closed = True
                eyes_closed_start = now
                blink_start = now
                word_pause_notified = False

            elif not currently_closed and eyes_closed:
                eyes_closed = False
                blink_duration = now - blink_start
                eyes_open_start = now
                hold_progress = 0.0

                if blink_duration >= ACTIVATION_HOLD:
                    active = not active
                    if active:
                        play_beep_async(1200, 0.15, 0.4)
                    else:
                        play_beep_async(400, 0.3, 0.4)
                        if current_word:
                            sentence += current_word + " "
                            current_word = ""
                        morse_buffer = []
                elif active:
                    if blink_duration <= SHORT_BLINK_MAX:
                        morse_buffer.append(".")
                        play_beep_async(1000, 0.05, 0.25)
                    elif blink_duration >= LONG_BLINK_MIN:
                        morse_buffer.append("-")
                        play_beep_async(600, 0.1, 0.25)

            if eyes_closed:
                hold_duration = now - eyes_closed_start
                hold_progress = hold_duration / ACTIVATION_HOLD
            else:
                hold_progress = 0.0

            if active and not eyes_closed:
                open_duration = now - eyes_open_start
                if open_duration >= WORD_PAUSE and (current_word or morse_buffer) and not word_pause_notified:
                    if morse_buffer:
                        code = "".join(morse_buffer)
                        letter = REVERSE_MORSE.get(code, "?")
                        last_letter = letter
                        current_word += letter
                        morse_buffer = []
                    if current_word:
                        sentence += current_word + " "
                        speak_word(current_word)
                        current_word = ""
                        play_beep_async(700, 0.15, 0.35)
                    word_pause_notified = True
                    eyes_open_start = now
                elif open_duration >= LETTER_PAUSE and morse_buffer:
                    code = "".join(morse_buffer)
                    if code == "." * len(code) and len(code) >= 8:
                        morse_buffer = []
                        if current_word:
                            current_word = current_word[:-1]
                            play_beep_async(300, 0.12, 0.3)
                        elif sentence:
                            sentence = sentence.rstrip()
                            if sentence:
                                sentence = sentence[:-1]
                                if sentence and not sentence.endswith(" "):
                                    current_word = sentence.split(" ")[-1]
                                    sentence = sentence[:len(sentence) - len(current_word)]
                            play_beep_async(300, 0.12, 0.3)
                    else:
                        letter = REVERSE_MORSE.get(code, "?")
                        last_letter = letter
                        current_word += letter
                        morse_buffer = []
                        play_beep_async(900, 0.07, 0.3)
                    word_pause_notified = False

            frame = np.zeros((WINDOW_HEIGHT, WINDOW_WIDTH, 3), dtype=np.uint8)

            blink_on = int((now - blink_cursor_timer) * 2) % 2 == 0

            draw_left_panel(frame, cam_frame, active, hold_progress)

            display_sentence = sentence + current_word
            draw_center_panel(frame, morse_buffer, last_letter, display_sentence, active, blink_on)

            draw_right_panel(frame, last_letter)

            ear_text = f"EAR: {ear:.2f}"
            ear_color = (0, 0, 255) if currently_closed else (0, 255, 0)
            draw_text(frame, ear_text, (10, WINDOW_HEIGHT - 15), 0.45, ear_color, 1)

            gaze_text = "GAZE: OK" if looking else "GAZE: AWAY"
            gaze_color = (0, 255, 0) if looking else (0, 0, 200)
            draw_text(frame, gaze_text, (150, WINDOW_HEIGHT - 15), 0.45, gaze_color, 1)

            cv2.imshow("Morse Code - Eye Blink Communication", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == 27 or key == ord("q"):
                break
            elif key == 32:
                full = (sentence + current_word).strip()
                if full:
                    speak_word(full)
            elif key == 8 or key == 127:
                if morse_buffer:
                    morse_buffer.clear()
                    play_beep_async(300, 0.12, 0.3)
                elif current_word:
                    current_word = current_word[:-1]
                    play_beep_async(300, 0.12, 0.3)
                elif sentence:
                    sentence = sentence.rstrip()
                    if sentence:
                        sentence = sentence[:-1]
                        if sentence and not sentence.endswith(" "):
                            current_word = sentence.split(" ")[-1]
                            sentence = sentence[:len(sentence) - len(current_word)]
                    play_beep_async(300, 0.12, 0.3)
                eyes_open_start = now

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
