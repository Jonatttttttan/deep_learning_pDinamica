import numpy as np
import torch
from IPython.core.pylabtools import figsize
from torch import nn
from torch.utils.data import Dataset, DataLoader
import torch.distributions.uniform as urand
import matplotlib.pyplot as plt

'''class Perceptron(object):

    def __init__(self, no_of_inputs):
        self.weights = np.zeros(no_of_inputs+1)

    def predict(self, inputs):
        summation = np.dot(inputs, self.weights[1:]) + self.weights[0] # Produto escalar dot
        if summation > 0:
            activation = summation
        else:
            activation = 0
        return activation'''


# Rede neural de 1 neurônio
class LineNetwork(nn.Module):
    # Inicialização
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(1, 1)
        )
        #self.layers = nn.Linear(1, 1) | Outra maneira

    # Como a rede computa
    def forward(self, x):
        return self.layers(x)

# Dataset treinamento
# 3.1 - Preparando a infraestrutura de dados
class AlgebricDataset(Dataset):
    def __init__(self, f, interval, nsamples):
        X = urand.Uniform(interval[0], interval[1]).sample([nsamples]) # Captura os dados uniformemente no intervalo passado
        self.data = [(x, f(x)) for x in X]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

line = lambda x: 2*x+3
interval = (-10, 10)
train_nsamples = 1000
test_nsamples = 100

train_dataset = AlgebricDataset(line, interval, train_nsamples)
test_dataset = AlgebricDataset(line, interval, test_nsamples)

train_dataloader = DataLoader(train_dataset, batch_size=train_nsamples, shuffle=True)
test_dataloader = DataLoader(test_dataset, batch_size=test_nsamples, shuffle=False)

device = "cuda" if torch.cuda.is_available() else "cpu"

model = LineNetwork().to(device)
# Hiperparâmetros de Otimização
# Função de perda (loss function)
# Erro quadrático médio (Mean Squared Error)
lossfunc = nn.MSELoss()
# Gradiente Descendente Estocástico
# SGD = Stochastic  Gradient Descent
optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
# taxa de aprendizado lr = learning rat

def train(model, dataloader, lossfunc, optimizer):
    model.train()
    cumloss = 0.0

    for X, y in dataloader:
        X = X.unsqueeze(1).float().to(device) # UNSQUEEZE(1) transforma em tensor [[],[],[],...]
        y = y.unsqueeze(1).float().to(device)

        pred = model(X)
        loss = lossfunc(pred, y)

        # zera gradientes acumulados
        optimizer.zero_grad()
        # computa os gradientes
        loss.backward()
        # Caminha para o mínimo local
        optimizer.step()

        # LOSS É UM tensor; item para obter o float
        cumloss += loss.item()
    return cumloss / len(dataloader)


def test(model, dataloader, lossfunc):
    model.eval()
    cumloss = 0.0

    with torch.no_grad():
        for X, y in dataloader:
            X = X.unsqueeze(1).float().to(device)  # UNSQUEEZE(1) transforma em tensor [[],[],[],...]
            y = y.unsqueeze(1).float().to(device)

            pred = model(X)
            loss = lossfunc(pred, y)

            # LOSS É UM tensor; item para obter o float
            cumloss += loss.item()
    return cumloss / len(dataloader)

# 3.3 Treinando a rede, de fato

# Para visualizar
def plot_comparasion(f, model, interval=(-10, 10), nsamples=10):
    fig, ax = plt.subplots(figsize=(10, 10))

    ax.grid(True, which="both")
    ax.spines["left"].set_position('zero')
    ax.spines['right'].set_color('none')
    ax.spines['bottom'].set_position('zero')
    ax.spines['top'].set_color('none')

    samples = np.linspace(interval[0], interval[1], nsamples)
    model.eval()
    with torch.no_grad():
        pred = model(torch.tensor(samples).unsqueeze(1).float().to(device))

    ax.plot(samples, list(map(f, samples)), "o", label="ground truth")
    ax.plot(samples, pred.cpu(), label="model")
    plt.legend()
    plt.show()


epochs = 101
for t in range(epochs):
    train_loss = train(model, train_dataloader, lossfunc, optimizer)
    if t % 10 == 0:
        print(f"Epoch: {t}; Train Loss: {train_loss}")
        plot_comparasion(line, model)

#test_loss = test(model, test_dataloader, lossfunc)
#print(f"Test Loss: {test_loss}")

# Outro exemplo para fixar
class MultiLayerNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(1, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
        )
    def forward(self, x):
        return self.layers(x)

multimodel = MultiLayerNetwork().to(device)
from math import cos
f = lambda x: cos(x/2)

train_dataset = AlgebricDataset(f, interval, train_nsamples)
test_dataset = AlgebricDataset(f, interval, test_nsamples)

train_dataloader = DataLoader(train_dataset, batch_size = train_nsamples, shuffle=True)
test_dataloader = DataLoader(test_dataset, batch_size = test_nsamples, shuffle=False)

lossfunc = nn.MSELoss()
optimizer = torch.optim.SGD(multimodel.parameters(), lr=1e-3)

epochs = 20001

for t in range(epochs):
    train_loss = train(multimodel, train_dataloader, lossfunc, optimizer)
    if t % 1000 == 0:
        print(f"Epoch: {t}; Train Loss: {train_loss}")
        plot_comparasion(f, multimodel)

test_loss = test(multimodel, test_dataloader, lossfunc)

# Tutoriais do PyTorch
# Playlist Machine Learning com Python
# Canal peixe Babel
# Canal Universo Discreto
# Livro Deep Learning, Ian GoodFellow
# Fundamentos e Tendências em Visão e Processamento de Imagens (Curso do IMPA)
# Playlist Diário de Pesquisa
