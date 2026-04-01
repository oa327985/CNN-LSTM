import torch
import torch.nn as nn
import torch.nn.functional as F

class CNN_LSTM_Drowsiness(nn.Module):

    def __init__(self):
        super(CNN_LSTM_Drowsiness, self).__init__()

        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)

        self.pool = nn.MaxPool2d(2,2)

        self.fc_cnn = nn.Linear(128 * 8 * 8, 256)

        self.lstm = nn.LSTM(
            input_size=256,
            hidden_size=128,
            num_layers=2,
            batch_first=True
        )

        self.fc = nn.Linear(128, 2)

    def forward(self, x):

        batch, time, C, H, W = x.size()
        cnn_out = []

        for t in range(time):
            frame = x[:, t, :, :, :]

            x1 = F.relu(self.conv1(frame))
            x1 = self.pool(x1)

            x1 = F.relu(self.conv2(x1))
            x1 = self.pool(x1)

            x1 = F.relu(self.conv3(x1))
            x1 = self.pool(x1)

            x1 = x1.reshape(batch, -1)
            x1 = F.relu(self.fc_cnn(x1))

            cnn_out.append(x1)

        cnn_out = torch.stack(cnn_out, dim=1)
        lstm_out, _ = self.lstm(cnn_out)

        out = lstm_out[:, -1, :]
        out = self.fc(out)

        return out
