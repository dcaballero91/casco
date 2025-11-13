from ultralytics import YOLO

def main():
    # Carga el modelo
    model = YOLO('yolov8n.pt')
    # Entrena el modelo
    model.train(data='./yolov8/data.yaml', epochs=50, imgsz=640, device='cuda')

if __name__ == '__main__':
    main()