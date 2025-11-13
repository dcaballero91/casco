from flask import Flask, render_template, Response
import sqlite3
import os
import cv2
from ultralytics import YOLO
import math
import cvzone
from datetime import datetime

app = Flask(__name__, template_folder=os.path.join(os.path.dirname(__file__), 'templates'))

# Inicializa el modelo y la cámara
model = YOLO("runs/detect/train4/weights/best.pt")
cap = cv2.VideoCapture(0)
classNames = ['Con Casco', 'Sin Casco']

def generate_frames():
    while True:
        success, frame = cap.read()
        if not success:
            break
        else:
            # Detección
            results = model(frame, stream=True)
            for r in results:
                boxes = r.boxes
                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0]
                    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                    w, h = x2 - x1, y2 - y1
                    cvzone.cornerRect(frame, (x1, y1, w, h))
                    conf = math.ceil((box.conf[0] * 100)) / 100
                    cls = int(box.cls[0])
                    cvzone.putTextRect(frame, f'{classNames[cls]} {conf}', (max(0, x1), max(35, y1)), scale=1, thickness=1)

                    # Guarda en DB y foto si es "Sin Casco" con confianza > 50%
                    if classNames[cls] == 'Sin Casco' and conf > 0.5:
                        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                        foto_path = f'static/violacion_{timestamp}.jpg'
                        cropped_img = frame[y1:y2, x1:x2]
                        cv2.imwrite(foto_path, cropped_img)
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

            # Convierte el frame a JPEG para el stream
            ret, buffer = cv2.imencode('.jpg', frame)
            frame = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/')
def index():
    conn = sqlite3.connect('database.db')
    c = conn.cursor()
    c.execute("SELECT timestamp, confianza, descripcion, foto_path FROM violaciones ORDER BY id DESC LIMIT 5")
    violaciones = c.fetchall()
    conn.close()
    return render_template('index.html', violaciones=violaciones)

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)