import cv2
import math
import cvzone
from ultralytics import YOLO
import sqlite3
from datetime import datetime
import os

# Carga el modelo entrenado
model = YOLO("runs/detect/train4/weights/best.pt")  # Ruta al modelo entrenado

# Nombres de clases en español según tu dataset
classNames = ['Con Casco', 'Sin Casco']

# Inicia la cámara web
cap = cv2.VideoCapture(0)

# Crea la carpeta static si no existe
if not os.path.exists('static'):
    os.makedirs('static')

while True:
    success, img = cap.read()
    if not success:
        break
    
    # Detección
    results = model(img, stream=True)
    
    for r in results:
        boxes = r.boxes
        for box in boxes:
            # Coordenadas de la caja
            x1, y1, x2, y2 = box.xyxy[0]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            
            # Ancho y alto
            w, h = x2 - x1, y2 - y1
            
            # Dibuja rectángulo
            cvzone.cornerRect(img, (x1, y1, w, h))
            
            # Confianza y clase
            conf = math.ceil((box.conf[0] * 100)) / 100
            cls = int(box.cls[0])
            
            # Texto con clase y confianza en español
            cvzone.putTextRect(img, f'{classNames[cls]} {conf}', (max(0, x1), max(35, y1)), scale=1, thickness=1)
            
            # Si detecta "Sin Casco" con confianza > 50%, guarda en la base de datos y captura foto
            if classNames[cls] == 'Sin Casco' and conf > 0.5:
                # Genera un nombre único para la foto basado en timestamp
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                foto_path = f'static/violacion_{timestamp}.jpg'
                
                # Recorta la región de la detección y guarda la foto
                cropped_img = img[y1:y2, x1:x2]
                cv2.imwrite(foto_path, cropped_img)
                
                # Conecta a la DB y guarda
                conn = sqlite3.connect('database.db')
                c = conn.cursor()
                c.execute('''CREATE TABLE IF NOT EXISTS violaciones
                             (id INTEGER PRIMARY KEY AUTOINCREMENT,
                              timestamp TEXT,
                              confianza REAL,
                              descripcion TEXT,
                              foto_path TEXT)''')
                c.execute("INSERT INTO violaciones (timestamp, confianza, descripcion, foto_path) VALUES (?, ?, ?, ?)",
                          (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), conf, "Persona detectada sin casco", foto_path))
                conn.commit()
                conn.close()

    # Muestra la imagen
    cv2.imshow("Detección de Casco", img)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Libera recursos
cap.release()
cv2.destroyAllWindows()