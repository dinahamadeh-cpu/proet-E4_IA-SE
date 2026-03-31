import serial
import numpy as np
import cv2
import os
from datetime import datetime

# ================== CONFIG ==================
SERIAL_PORT = "COM4"
BAUD_RATE = 2000000
TIMEOUT = 2
INVERT_COLORS = True
RECORD_FPS = 5.0

print(f"Dossier de travail : {os.getcwd()}")

# ============== OUTILS SÉRIE ==============
def read_image_bytes(ser, size):
    """Lit exactement size octets depuis le port série"""
    buffer = bytearray()
    while len(buffer) < size:
        buffer += ser.read(size - len(buffer))
    return buffer

# ============== IMAGE UTILS ==============
def rgb565_to_bgr(frame_bytes, width, height):
    """Convertit une image RGB565 brute en image BGR OpenCV"""
    pixels = np.frombuffer(frame_bytes, dtype=np.uint8).reshape((height, width, 2))

    if INVERT_COLORS:
        high, low = pixels[:, :, 1], pixels[:, :, 0]
    else:
        high, low = pixels[:, :, 0], pixels[:, :, 1]

    rgb565 = (high.astype(np.uint16) << 8) | low.astype(np.uint16)

    r = ((rgb565 >> 11) & 0x1F) * 255 // 31
    g = ((rgb565 >> 5) & 0x3F) * 255 // 63
    b = (rgb565 & 0x1F) * 255 // 31

    return np.dstack((b, g, r)).astype(np.uint8)

def zoom_image(image, factor=2):
    """Agrandit l’image sans flou"""
    h, w = image.shape[:2]
    return cv2.resize(image, (w * factor, h * factor), interpolation=cv2.INTER_NEAREST)

# ============== VIDEO UTILS ==============
def start_video_writer(width, height):
    """Crée un enregistreur vidéo OpenCV"""
    filename = f"video_{datetime.now().strftime('%H-%M-%S')}.avi"
    fourcc = cv2.VideoWriter_fourcc(*"XVID")
    writer = cv2.VideoWriter(filename, fourcc, RECORD_FPS, (width, height))
    print(f"[REC] Démarré : {filename}")
    return writer

def draw_record_indicator(frame):
    """Affiche l’indicateur REC"""
    cv2.circle(frame, (30, 30), 10, (0, 0, 255), -1)
    cv2.putText(frame, "REC", (50, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

# ================= MAIN ==================
def main():
    print(f"Connexion à {SERIAL_PORT}...")
    ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=TIMEOUT)
    ser.set_buffer_size(rx_size=100_000, tx_size=100_000)

    print("[q] Quitter | [r] Enregistrer")

    width = height = 0
    recording = False
    video = None

    while True:
        message = ser.readline().decode(errors="ignore").strip()

        if message.startswith("WIDTH"):
            width = int(message.split(":")[1])
            continue

        if message.startswith("HEIGHT"):
            height = int(message.split(":")[1])
            continue

        if message != "DATA_BEGIN" or width == 0 or height == 0:
            continue

        # --- Réception image ---
        frame_size = width * height * 2
        frame_bytes = read_image_bytes(ser, frame_size)

        # --- Traitement image ---
        frame = rgb565_to_bgr(frame_bytes, width, height)
        frame = zoom_image(frame)

        # --- Enregistrement ---
        if recording:
            if video is None:
                video = start_video_writer(frame.shape[1], frame.shape[0])
            video.write(frame)
            draw_record_indicator(frame)

        # --- Affichage ---
        cv2.imshow("OV7670 Stream", frame)

        # --- Clavier ---
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("r"):
            recording = not recording
            if not recording and video:
                video.release()
                video = None
                print("[STOP] Enregistrement terminé")

    if video:
        video.release()
    ser.close()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()