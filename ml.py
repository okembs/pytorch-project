import torch
from torch import nn 
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import ToTensor


from torchtext.models import T5Transform , T5_BASE_GENERATION
from functools import partial
from torchtext.datasets import CNNDM
from torchtext.prototype.generate import GenerationUtils

#train and test the datasets
training_data = datasets.FashionMNIST(
    root="data",
    train=True,
    download=True,
    transform=ToTensor(),
)

#test data  for the datsets
test_data = datasets.FashionMNIST(
    root="data",
    train=False,
    download=True,
    transform=ToTensor()
)

batch_size = 64

#create data loaders 
train_Dataloader = DataLoader(training_data , batch_size=batch_size);
test_DataLoader = DataLoader(test_data , batch_size=batch_size)
# loop before training in the testDataLoader
for X , y in test_DataLoader :
    print(f'Shape of X [N , C , H , W]: {X.shape}')
    print(f"Shape of y [N , C , H ,W ]: {y.dtype}")
    break




#define the computation device we are supposed to use 
device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
print(f"using device : {device}")


#define the model 
class NeuralNetwork(nn.Module) : 
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(28*28 , 512),
            nn.ReLU(),
            nn.Linear(512 , 512),
            nn.ReLU(),
            nn.Linear(512 , 10)
        )

    def forward(self , x) : 
        x = self.flatten(x)
        logits = self.linear_relu_stack(x)
        return logits

model = NeuralNetwork().to(device)
print(model)


#optimizing the model parameters 
#when training a model we need a loss function and a optimizer 
learning_rate = 1e-3
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters() , lr=learning_rate)

# a train function  for training the model
def train(dataloader , loss_fn  , model , optimizer) : 
    size = len(dataloader.dataset)
    model.train()
    for batch , (X , y) in enumerate(dataloader) : 
        X , y  = X.to(device) , y.to(device)

        #compute prediction error
        #note the loss function takes the prediction and the true label
        pred = model(X)
        loss = loss_fn(pred , y)

        #backpropagation
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        if batch % 100 == 0 : 
            loss , current  = loss.item(), (batch + 1) * len(X)
            print(f"loss function is {loss :>7f} [{current: >5d}/ {size :> 5d}]")


#test the model to see if it is learning 
def test(dataloader , model , loss_fn) : 
    size = len(dataloader.dataset)
    num_bacthes = len(dataloader)
    model.eval()
    test_loss , correct = 0 , 0 
    with torch.no_grad() : 
        for X , y in dataloader : 
            X , y = X.to(device) , y.to(device)
            pred = model(X)
            test_loss += loss_fn(pred , y).item()
            correct += (pred.argmax(1)== y).type(torch.float).sum().item()

    test_loss /= num_bacthes
    correct /= size
    print(f" Test error : accurancy: {(100*correct) :>0.1f}% , Avg loss : {test_loss :> 8f} \n")



#defining the epochs for iterating the model 
epochs = 5
for t in range(epochs):
    print(f"Epoch {t+1}\n-------------------------------")
    train(train_Dataloader,  loss_fn, model ,optimizer)
    test(test_DataLoader, model, loss_fn)
print("Done!")


#saving the model 
torch.save(model.state_dict() , "model.pth")
print('saved pytorch model state to mode.pth')

# load the model we just trained to use 
model.load_state_dict(torch.load("model.pth" , weights_only=True))


#okay let use the model for making prediction 
# let predict base on the model
classes = ["T-shirt" , "Trouser", "Pullover", "Dress" , "Coat" , "Sandal", "Shirt", "Sneaker" , "Bag" , "ankleBoot"]
model.eval();
x , y = test_data[0][0] , test_data[0][1]

with torch.no_grad() : 
    x = x.to(device)
    pred = model(x) #meaning the prediction 
    predicted , actual = classes[pred[0].argmax(0)] , classes[y]
    print(f"predicted : {predicted} : , actual Data : {actual}")



#creating a nlp model using pytorch 
padding_idx = 0 
eos_idx = 1 
max_seq_len = 5
t5_sp_model_path = torch.load('t5_tokenizer_base.model' , weights_only=False)
"https://download.pytorch.org/models/text/t5_tokenizer_base.model"




#use the t5base model 
t5_base = T5_BASE_GENERATION
transform = t5_base.transform()
modelLLm = t5_base.get_model()
sequence_generator = GenerationUtils(modelLLm)
modelLLm.eval()



#creating the cdmn data pipeline 
cndm_batchsize = 5
cndm_datapipe = CNNDM(split="test")
task = 'summarise'

def apply_prefix(task , x) : 
    return f"{task} + {x[0]} , {x[1]}"

cndm_datapipe = cndm_datapipe.map(partial(apply_prefix, task))
cndm_datapipe = cndm_datapipe.batch(cndm_batchsize)
cndm_datapipe = cndm_datapipe.rows2columnar(['article' , 'abstract'])
cndm_dataloader = DataLoader(cndm_datapipe , batch_size=None)


#generate the summaries 
batch = next(iter(cndm_dataloader))
input_text = batch["article"]
target = batch["abstract"]
beam_size = 1

model_input = transform(input_text)
model_ouput = sequence_generator(model_input , eos_idx=eos_idx,num_beams=beam_size)
output_text = transform.decode(model_ouput.tolist())

for i in range(cndm_batchsize) : 
    print(f"example {i+1}:\n")
    print(f"prediction output {output_text[i]}\n")
    print(f"target: { target[i]} \n\n")
