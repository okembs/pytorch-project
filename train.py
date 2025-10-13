import torch 
import lightning as L
from torch import nn
import torch.nn.functional as F
from torchvision.datasets import MNIST
from torchvision.transforms import ToTensor
import os
from torch.utils.data import DataLoader

class Encoder(nn.Module) : 
    def __init__(self):
        super().__init__()
        self.l1 = nn.Sequential(
            nn.Linear(28*28 , 64),
            nn.ReLU(),
            nn.Linear(64 , 3)
        )

    def forward(self , x) : 
        return self.l1(x)
        

class Decoder(nn.Module) : 
    def __init__(self):
        super().__init__() 
        self.l1 = nn.Sequential(
            nn.Linear(3 , 64),
            nn.ReLU(),
            nn.Linear(64 , 28 , 28)
        )

    def forward(self , x):
        return self.l1(x)



class LitAutoEncoder(L.LightningModule) : 
    def __init__(self , encoder , decoder) : 
        super().__init__() 
        self.encoder = encoder
        self.decoder = decoder

    def training_step(self, batch, batch_idx):
            # training_step defines the train loop.
        x, _ = batch
        x = x.view(x.size(0), -1)
        z = self.encoder(x)
        x_hat = self.decoder(z)
        loss = F.mse_loss(x_hat , x)
        return loss
        
    
    #this is the func for the configure optimisr
    def configure_optimizers(self) : 
        optimizer = torch.optim.Adam(self.parameters() , lr=1e-3)
        return optimizer


# defning the training datasets 
datasets = MNIST(
    os.getcwd(),
    download=True,
    transform=ToTensor()
)

train_loader = DataLoader(datasets)
#name the model
model = LitAutoEncoder(Encoder() , Decoder())

#train the model 
trainer = L.Trainer()
trainer.fit(model , train_dataloaders=train_loader)