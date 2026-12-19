"""
Fuente: youtu.be/Gx_I2y3L8is

Transfer Learning de un modelo pre-entrando para determinar si un paciente tiene neuomonia en base a un estudio de pulmones de xray

Dataset: kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia
"""

import os
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models

from sklearn.metrics import accuracy_score

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'device: {device}')

class PneuomoniaDataset(Dataset):

    def __init__(self, root_dir, transform=None):
        super().__init__()
        self.root_dir = root_dir
        self.transform = transform #todo lo que nec para Resnet18 - dim 224 x 224 y mean y std
        self.image_paths = []
        self.labels = []

        for label in ['NORMAL', 'PNEUMONIA']:
            class_dir = os.path.join(root_dir, label)
            for img_name in os.listdir(class_dir):
                self.image_paths.append(os.path.join(class_dir, img_name))
                self.labels.append(0 if label == 'NORMAL' else 1)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        img_path = self.image_paths[index]
        image = Image.open(img_path).convert('RGB')
        label = self.labels[index]

        if self.transform:
            image = self.transform(image)

        return image, label


transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]) #aplica para cada canal rgb x' = (x - mean) / std
])

train_dataset = PneuomoniaDataset(root_dir='../datasets/chest_xray/train', transform=transform)
test_dataset = PneuomoniaDataset(root_dir='../datasets/chest_xray/test', transform=transform)
val_dataset = PneuomoniaDataset(root_dir='../datasets/chest_xray/val', transform=transform)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
model.fc = nn.Linear(model.fc.in_features, 2) #in the end two neurons for normal and pneuomonia
model = model.to(device)

criterion = nn.CrossEntropyLoss() #loss function
optimizer = optim.Adam(model.parameters(), lr=0.001)

num_epochs = 10

for epoch in range(num_epochs):
    model.train() #xq invoco model.eval a lo ult
    running_loss = 0.0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward() #backpropagation step

        optimizer.step()

        running_loss += loss

    avg_loss = running_loss / len(train_loader)

    print(f"Epoch {epoch + 1}, loss: {avg_loss}")

    model.eval()
    val_labels = []
    val_preds = []

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            _, preds = torch.max(outputs, 1) #top output - to get only one value

            val_labels.extend(labels.cpu().numpy())
            val_preds.extend(preds.cpu().numpy())

    val_accuracy = accuracy_score(val_labels, val_preds)
    print(f'Validation accuracy: {val_accuracy}')


model.eval()
test_labels = []
test_preds = []

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        _, preds = torch.max(outputs, 1) #top output - to get only one value

        test_labels.extend(labels.cpu().numpy())
        test_preds.extend(preds.cpu().numpy())

test_accuracy = accuracy_score(test_labels, test_preds)
print(f'Test accuracy: {test_accuracy}')

torch.save(model.state_dict(), 'pneumonia_classifier.pth')