import torch
import time
from torch import nn
import torch.optim as optim 
import torchvision
from torchvision import datasets , models , transforms
import os 
from torch.optim import lr_scheduler
from PIL import Image
import numpy as np
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from torch.utils.data import dataloader
import hymenoptera_data.train.ants
from tempfile import TemporaryDirectory
import hymenoptera_data.val



#define the training device 
device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
print(f"using device : {device}")



#setting the data transforms 
data_transforms = {
    "train": transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485 , 0.456 , 0.406] , [0.229,0.224 ,0.225])
    ]),
    'val': transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485 , 0.456 , 0.406] , [0.229,0.224 ,0.225])  
    ])
}

data_dir = './hymenoptera_data'

image_datasets = {
    x: datasets.ImageFolder(os.path.join(data_dir , x) , data_transforms[x])
    for x in ['train' ,'val']
}

data_loader = {
    x: DataLoader(image_datasets[x] , batch_size=4 , shuffle=True , num_workers=0)
    for x in ['train' ,'val']
}

datasets_size = {
    x: len(image_datasets[x]) for x in ['train' , 'val']
}

classes = image_datasets['train'].classes


device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
print(f"using device : {device}")

# use the resnet 18 model

model = models.resnet18(weights='IMAGENET1K_V1')
num_ftrs = model.fc.in_features

model_ft = nn.Linear(num_ftrs ,2)

loss_fn = nn.CrossEntropyLoss()

optimizer_ft = optim.SGD(model_ft.parameters() ,lr=1e-3  , momentum=0.9)
scheduler = lr_scheduler.StepLR(optimizer_ft , step_size=7 , gamma=0.1)


#train the model
def train(model, loss_fn , optimizer ,scheduler , num_epoch:int= 25) :
    since = time.time()

    #save the temporary directory to this one 
    with TemporaryDirectory() as temp_dir : 
        best_model_path = os.path.join(temp_dir , 'best_model_param.pt')
        torch.save(model , best_model_path)
        best_acc = 0.0 


        for epoch in range(num_epoch) : 
            print(f'Epoch {epoch}/{num_epoch - 1}')

            #loop between the train and val
            for phase in ['train' , 'val'] : 
                if phase == 'train' : 
                    model.train()
                else : 
                    model.eval()


                running_loss = 0 
                running_acc = 0

                #iterate over data 
                for inputs , labels in data_loader[phase] : 
                    inputs = inputs.to(device)
                    labels = labels.to(device)

                    # the zero optimizer 
                    optimizer.zero_grad()

                    #forward mechanism
                    with torch.set_grad_enabled(phase == 'train') : 
                        outputs = model(outputs)
                        _ , preds = torch.max(outputs , 1) # predict the model
                        print(f'predicts : {preds}')
                        loss = loss_fn(outputs, preds)

                        #backward  mechanism 
                        if phase  == 'train' : 
                            loss.backward()
                            optimizer.step()


                    #statistics 
                    running_loss += loss.item() * inputs.size(0)
                    running_acc += torch.sum(preds == labels.data)
                if phase == 'train' : 
                    scheduler.step()

                epoch_loss =  running_loss / datasets_size[phase]
                epoch_acc = running_acc.double() / datasets_size[phase]

                print(f'phase {phase}  : loss :{epoch_loss :.4f} acc : {epoch_acc :.4f}')

                #deep copy the model 
                if phase == 'val' and epoch_acc > best_acc : 
                    best_acc = epoch_acc 

                    #save the model 
                    torch.save(model.state.dict() , best_model_path)


            
        print()

        time_elapsed = time.time() - since
        print(f"Training complete in {time_elapsed // 60 :.4f}")

        model.load_state.dict(torch.load(best_model_path , weights_only=True))
    return model


train(model_ft , loss_fn , optimizer_ft , scheduler)
