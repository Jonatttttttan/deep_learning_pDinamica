import torch
import matplotlib.pyplot as plt
import os

from torchvision.datasets import CIFAR10


DATA_DIR = "C:\\Users\\Nitro\\Desktop\\Redes-Neurais\\Datasets\\CIFAR10\\Train"
CATEGORIES = ['avião', 'carro', 'pássaro', 'gato', 'cervo', 'cachorro', 'sapo', 'cavalo', 'navio', 'caminhao']

cifar10_train = CIFAR10(DATA_DIR, train=True, download=True)
cifar10_test = CIFAR10(DATA_DIR, train=False, download=True)

print(str(len(cifar10_train)) + "-" + str(len(cifar10_test)))

# Mostra imagem aleatória
def lookat_dataset(dataset, istensor=False):
    figure = plt.figure(figsize=(8,8)) # Gera figura 8 x 8
    rows, cols = 2, 2 # 2 linhas e 2 colunas
    for i in range(1, 5): # Índice de 1 a 4
        sample_idx = torch.randint(len(dataset), size=(1,)).item() # Amostrando aleatoriamente a imagem (índice)
        img, label = dataset[sample_idx] # Captura a imagem e a label
        figure.add_subplot(rows, cols, i) # Figura de 2 linhas e duas colunas, acessa índice i
        plt.title(CATEGORIES[label])
        plt.axis('off')
        if istensor:
            plt.imshow(img.squeeze().permute(1, 2, 0))
        else:
            plt.imshow(img)
    plt.show()
lookat_dataset(cifar10_train)

# Pre-processando os dados
import torchvision.transforms as T
prep_transform = T.Compose(
    [
        T.ToTensor(),
        T.Normalize(
            (0.4914, 0.4822, 0.4465),
            (0.2470, 0.2435, 0.2616)
        )
    ]
)

tensor_train = CIFAR10(DATA_DIR, train=True,
                       download=False, transform = prep_transform)
tensor_test = CIFAR10(DATA_DIR, train=False,
                      download=False, transform = prep_transform)

imgs = torch.stack([img_t for img_t, _ in tensor_train], dim=3)
print(f"Forma da imagem - {imgs.shape}") # ([3, 32, 32, 5000]) -> 3 canais de cor (RGB), 32 x 32 (imagem quadrada), 50000 (qtd exemplos)

#print(f" Media dos valores RGB das imagens - {imgs.view(3, -1).mean(dim=1)}") # Calcula a média do dataset de imagens
#print(f" Desvio padrão dos valores RGB das imagens - {imgs.view(3, -1).std(dim=1)}") # Calcula o desvio padrão do dataset de imagens

# lookat_dataset(tensor_train, True)

# Criando Dataloaders
from torch.utils.data import DataLoader
batch_size = 64
train_loader = DataLoader(tensor_train, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(tensor_test, batch_size=batch_size, shuffle=True)

# Construindo rede MLP - Multilayer Perceptron
from torch import nn

class MLPClassifier(nn.Module):
    def __init__(self):
        super().__init__()

        self.flatten = nn.Flatten() # Planifica vetores de imagens

        self.layers = nn.Sequential(
            nn.Linear(32 * 32 * 3, 256), # 32 pixels * 32 pixels * 3 RGB
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 10),
        )
    def forward(self, x):
        v = self.flatten(x) # Planifica vetores de imagens
        return self.layers(v)

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Rodando na {device}")

model = MLPClassifier().to(device)



# Escolhendo os hiperparâmetros de otimização
optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
lossfunc = nn.CrossEntropyLoss()

def train(model, dataloader, lossfunc, optimizer):
    model.train()
    cumloss = 0.0
    for img, labels in dataloader:
        img = img.to(device)
        labels = labels.to(device)

        pred = model(img)

        loss = lossfunc(pred, labels)

        # zera os gradientes acumulados
        optimizer.zero_grad()
        # computa os gradientes
        loss.backward()
        # anda, de fato, na direção que reduz o erro local
        optimizer.step()

        # loss é um tensor; item para obter o float
        cumloss += loss.item()
    return cumloss / len(dataloader)

def validate(model, dataloader, lossfunc):
    model.eval()
    cumloss = 0.0

    with torch.no_grad():
        for img, labels in dataloader:
            img, labels = img.to(device), labels.to(device)

            pred = model(img)
            loss = lossfunc(pred, labels)
            cumloss += loss.item()
    return cumloss / len(dataloader)

# Visualização da perda
def plot_losses(losses):
    fig = plt.figure(figsize=(13, 5))
    ax = fig.gca()
    for loss_name, loss_values in losses.items():
        ax.plot(loss_values, label=loss_name)
    ax.legend(fontsize="16")
    ax.set_xlabel("Iteration", fontsize="16")
    ax.set_ylabel("Loss", fontsize="16")
    ax.set_title("Loss vs iterations", fontsize="16")

'''epochs = 31
train_losses = []
test_losses = []
for t in range(epochs):
    train_loss = train(model, train_loader, lossfunc, optimizer)
    train_losses.append(train_loss)
    if t % 10 == 0:
        print(f"Epoch: {t}; Train Loss: {train_loss}")
    test_loss = validate(model, test_loader, lossfunc)
    test_losses.append(test_loss)


losses = {"Train_loss": train_losses, "Test_loss": test_losses}
plt_losses = (losses)'''

def make_confusion_matrix(model, loader, n_classes):
    confusion_matrix = torch.zeros(n_classes, n_classes, dtype=torch.int64)
    with torch.no_grad():
        for i, (img, labels) in enumerate(loader):
            img = img.to(device)
            labels = labels.to(device)
            outputs = model(img)
            _, predicted = torch.max(outputs, 1)
            for t, p in zip(torch.as_tensor(labels, dtype=torch.int64).view(-1),
                torch.as_tensor(predicted, dtype=torch.int64).view(-1)):
                confusion_matrix[t, p] += 1
    return confusion_matrix

def evaluate_accuracy(model, dataloader, classes, verbose=True):
    # prepare to count predictions for each class
    correct_pred = {classname: 0 for classname in classes}
    total_pred = {classname: 0 for classname in classes}

    confusion_matrix = make_confusion_matrix(model, dataloader, len(classes))
    if verbose:
        total_correct = 0.0
        total_prediction = 0.0
        for i, classname in enumerate(classes):
            correct_count = confusion_matrix[i][i].item()
            class_pred = torch.sum(confusion_matrix[i]).item()

            total_correct += correct_count
            total_prediction += class_pred

            accuracy = 100 * float(correct_count) / class_pred
            print("Accuracy for class {:5s} is: {:.1f} %".format(classname,
                                                                 accuracy))
    print("Global accuracy is {:.1f}".format(100 * total_correct/total_prediction))
    return  confusion_matrix

def test(model, dataloader, classes):
  # prepare to count predictions for each class
  correct_pred = {classname: 0 for classname in classes}
  total_pred = {classname: 0 for classname in classes}

  # again no gradients needed
  with torch.no_grad():
      for images, labels in dataloader:
          images, labels = images.to(device), labels.to(device)
          outputs = model(images)
          _, predictions = torch.max(outputs, 1)
          # collect the correct predictions for each class
          for label, prediction in zip(labels, predictions):
              if label == prediction:
                  correct_pred[classes[label]] += 1
              total_pred[classes[label]] += 1

  # print accuracy for each class
  total_correct = 0.0
  total_prediction = 0.0
  for classname, correct_count in correct_pred.items():
      total_correct += correct_count
      total_prediction += total_pred[classname]
      accuracy = 100 * float(correct_count) / total_pred[classname]
      print("Accuracy for class {:5s} is: {:.1f} %".format(classname,
                                                    accuracy))
  print("Global acccuracy is {:.1f}".format(100 * total_correct/total_prediction))

confusion_matrix = evaluate_accuracy(model, test_loader, CATEGORIES)

# Visualizar matriz de confusão
import seaborn as sn
plt.figure(figsize=(12, 12))
sn.set(font_scale=1.4)
sn.heatmap(confusion_matrix.tolist(), annot=True, annot_kws={"size": 16}, fmt='d')
plt.show()

# Classe de rede convolucional
class ConvolutionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.convlayer = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=(3, 3)), # stride -> Saltos, Padding -> Espaços fora da imagem | input =3 por ser RGB; Saída = 16
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(16, 32, kernel_size=(3, 3)),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )

        self.linearlayer = nn.Sequential(
            nn.Linear(1152, 256),
            nn.ReLU(),
            nn.Linear(256, 10)
        )
    def forward(self, x):
         # aprende as features
         x = self.convlayer(x)
         x = torch.flatten(x, 1) # Planificar em 1 dimensão
         return self.linearlayer(x)

convmodel = ConvolutionModel().to(device)
conv_optimizer = torch.optim.SGD(convmodel.parameters(), lr=0.001)
conv_loss = nn.CrossEntropyLoss()

# Treinamento convolucional
print("Convolução")
epochs = 31
train_losses = []
test_losses = []
for t in range(epochs):
    train_loss = train(convmodel, train_loader, conv_loss, conv_optimizer)
    train_losses.append(train_loss)
    if t % 10 == 0:
        print(f"Epoch: {t}; Train Loss: {train_loss}")
    test_loss = validate(convmodel, test_loader, conv_loss)
    test_losses.append(test_loss)

convlosses = {"Train loss": train_losses, "Test loss": test_loss}
plot_losses(convlosses)

conv_confusion_matrix = evaluate_accuracy(convmodel,
                                          test_loader,
                                          CATEGORIES)

# Visualizar matriz de convolução
import seaborn as sn
plt.figure(figsize=(12, 12))
sn.set(font_scale=1.4)
sn.heatmap(confusion_matrix.tolist(), annot=True, annot_kws={"size": 16}, fmt='d')
plt.show()

# Minhas imagens
caminho_ave = "C:\\Users\\Nitro\\Downloads\\Pássaros-3.jpg"
caminho_carro = "C:\\Users\\Nitro\\Downloads\\images.jpg"

from PIL import Image
img = Image.open(caminho_ave)
print(img)
prep_transforms = T.Compose(
    [
        T.Resize((32, 32)),
        T.ToTensor(),
        T.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
    ]
)
img_tensor = prep_transforms(img)
plt.imshow(img_tensor.permute(1, 2, 0)) # 32 X 32 X 3 -> 1, 2 ,0 (índices)

batch = img_tensor.unsqueeze(0).to(device) # Estende [ [n], [n2]]

convmodel.eval()

output = convmodel(batch)
print(output)

probs = torch.nn.functional.softmax(output, dim=1) * 100
prob_dict = {}
for i, classname in enumerate(CATEGORIES):
    prob = probs[0][i].item()
    print(f"{classname}: probabilidade: {prob:.2f}")
    prob_dict[classname] = [prob]

import pandas as pd
df_prob = pd.DataFrame.from_dict(prob_dict)
df_prob.plot(kind='barh', figsize=(12, 8))
