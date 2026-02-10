import serial
import numpy as np
import cv2
import time
import os
import mediapipe as mp

# --- CONFIGURATION ---
SERIAL_PORT = 'COM6'      
BAUD_RATE = 2000000
AI_INPUT_SIZE = (96, 96) # Roboflow redimensionnera, mais on garde le format carré
DATASET_ROOT = "dataset_skeleton"

# Vos classes (les chiffres que vous voulez faire)
CLASSES = ["0", "1", "2", "3", "4", "5"]
current_class_index = 0

# Initialisation MediaPipe (Le détecteur de squelette automatique)
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.5)
mp_drawing = mp.solutions.drawing_utils

# Création des dossiers
for c in CLASSES:
    os.makedirs(os.path.join(DATASET_ROOT, c), exist_ok=True)

INVERT_COLORS = True

def read_exact_bytes(ser, size):
    data = bytearray()
    while len(data) < size:
        chunk = ser.read(size - len(data))
        if not chunk:
            if len(data) == 0: return None
            break
        data.extend(chunk)
    return data

def get_yolo_pose_data(img_rgb, image_width, image_height, class_id):
    """
    Détecte la main et retourne la ligne de texte au format YOLO Pose
    Format: <class> <cx> <cy> <w> <h> <kpt1_x> <kpt1_y> <kpt1_v> ...
    """
    results = hands.process(img_rgb)
   
    if not results.multi_hand_landmarks:
        return None, None # Pas de main détectée

    # On prend la première main
    landmarks = results.multi_hand_landmarks[0]
   
    # 1. Calculer la Bounding Box (Le carré autour de la main)
    x_coords = [lm.x for lm in landmarks.landmark]
    y_coords = [lm.y for lm in landmarks.landmark]
   
    min_x, max_x = min(x_coords), max(x_coords)
    min_y, max_y = min(y_coords), max(y_coords)
   
    # Ajouter une petite marge (padding) autour de la boite
    padding = 0.05
    min_x = max(0, min_x - padding)
    max_x = min(1, max_x + padding)
    min_y = max(0, min_y - padding)
    max_y = min(1, max_y + padding)
   
    # Conversion en format centre (cx, cy, w, h)
    box_w = max_x - min_x
    box_h = max_y - min_y
    box_cx = min_x + box_w / 2
    box_cy = min_y + box_h / 2
   
    # 2. Construire la ligne de texte YOLO
    # Format: class_index center_x center_y width height (px1 py1 v1) (px2 py2 v2)...
    yolo_line = f"{class_id} {box_cx:.6f} {box_cy:.6f} {box_w:.6f} {box_h:.6f}"
   
    for lm in landmarks.landmark:
        # v=2 signifie "visible"
        yolo_line += f" {lm.x:.6f} {lm.y:.6f} 2.000000"
       
    return yolo_line, landmarks

def main():
    global current_class_index
    try:
        ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=2)
        ser.set_buffer_size(rx_size=100000, tx_size=100000)
    except Exception as e:
        print(e); return

    print(f"--- MODE SKELETON AUTO : CLASSE {CLASSES[current_class_index]} ---")
    print(" [ESPACE] : Sauvegarder (Seulement si le squelette est détecté !)")
    print(" [n] : Changer de chiffre")
    print(" [q] : Quitter")
   
    width = height = 0
   
    while True:
        try:
            line = ser.readline().decode('utf-8', errors='ignore').strip()
            if line.startswith("WIDTH:"): width = int(line.split(":")[1])
            elif line.startswith("HEIGHT:"): height = int(line.split(":")[1])
            elif line == "DATA_BEGIN":
                if width == 0: continue
                raw_data = read_exact_bytes(ser, width * height * 2)
               
                if raw_data and len(raw_data) == width * height * 2:
                    # Reconstruction Image
                    raw_arr = np.frombuffer(raw_data, dtype=np.uint8)
                    image_16bit = raw_arr.reshape((height, width, 2))
                   
                    if INVERT_COLORS:
                        hi, lo = image_16bit[:, :, 1], image_16bit[:, :, 0]
                    else:
                        hi, lo = image_16bit[:, :, 0], image_16bit[:, :, 1]
                       
                    full_16 = (hi.astype(np.uint16) << 8) | lo.astype(np.uint16)
                    r = ((full_16 & 0xF800) >> 11) * 255 // 31
                    g = ((full_16 & 0x07E0) >> 5) * 255 // 63
                    b = (full_16 & 0x001F) * 255 // 31
                    img_bgr = np.dstack((b, g, r)).astype(np.uint8)
                   
                    # On rogne l'image pour la rendre carrée (comme pour l'IA)
                    # C'est important que l'annotation corresponde à l'image finale
                    h, w, _ = img_bgr.shape
                    min_side = min(h, w)
                    start_x = (w - min_side) // 2
                    start_y = (h - min_side) // 2
                    img_cropped = img_bgr[start_y:start_y+min_side, start_x:start_x+min_side]
                   
                    # MediaPipe a besoin de RGB
                    img_rgb = cv2.cvtColor(img_cropped, cv2.COLOR_BGR2RGB)
                   
                    # --- DETECTION AUTOMATIQUE ---
                    # On pré-calcule l'annotation
                    # ATTENTION : class_id est toujours 0 ici car dans un projet Keypoint,
                    # on n'a souvent qu'une classe "hand". Si vous voulez distinguer les chiffres,
                    # Roboflow gère ça avec les dossiers ou il faudra ajuster.
                    # Pour l'instant, on met 0 (Hand) et on triera dans Roboflow.
                    yolo_data, landmarks = get_yolo_pose_data(img_rgb, min_side, min_side, 0)
                   
                    # --- AFFICHAGE ---
                    display = img_cropped.copy()
                   
                    status_color = (0, 0, 255) # Rouge (Pas de main)
                    if landmarks:
                        status_color = (0, 255, 0) # Vert (Main trouvée)
                        mp_drawing.draw_landmarks(display, landmarks, mp_hands.HAND_CONNECTIONS)
                   
                    cv2.putText(display, f"Num: {CLASSES[current_class_index]}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, status_color, 2)
                    cv2.imshow("Auto-Skeleton", display)
                   
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'): break
                   
                    elif key == 32: # ESPACE
                        if yolo_data is not None:
                            timestamp = int(time.time()*1000)
                            base_path = f"{DATASET_ROOT}/{CLASSES[current_class_index]}/{timestamp}"
                           
                            # 1. Sauvegarder l'image
                            cv2.imwrite(f"{base_path}.jpg", img_cropped)
                           
                            # 2. Sauvegarder l'annotation (.txt)
                            with open(f"{base_path}.txt", "w") as f:
                                f.write(yolo_data)
                               
                            print(f"OK : {CLASSES[current_class_index]} sauvegardé avec squelette !")
                        else:
                            print("ERREUR : Pas de main détectée, impossible d'annoter.")
                       
                    elif key == ord('n'):
                        current_class_index = (current_class_index + 1) % len(CLASSES)

        except KeyboardInterrupt: break
    ser.close(); cv2.destroyAllWindows()

if __name__ == "__main__": main()