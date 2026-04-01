import cv2
import numpy as np
import torch
from model import CNN_LSTM_Drowsiness

# Check for GPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model = CNN_LSTM_Drowsiness().to(device)
model.load_state_dict(torch.load("model.pth"))
model.eval()

cap = cv2.VideoCapture(0)
frames = []

while True:
    ret, frame = cap.read()
    frame = cv2.resize(frame, (64,64))
    frame = frame / 255.0

    frames.append(frame)

    if len(frames) == 30:
        frames_array = np.array(frames, dtype=np.float32)
        x = torch.from_numpy(frames_array).permute(0, 3, 1, 2).unsqueeze(0).to(device)

        with torch.no_grad():
            output = model(x)
        pred = torch.argmax(output)

        if pred == 1:
            print("DROWSY")
        else:
            print("AWAKE")

        frames = []

    cv2.imshow("Driver Monitoring", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
