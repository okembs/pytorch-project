#dgans implementation in pytorch for generatingimges
import os 
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
import torchvision.datasets as dset
import torchvision.utils as vutils 
import numpy as np 
import matplotlib.pyplot as plt 
import matplotlib.animation as animation 
from multiprocessing import  freeze_support


manual_seed:int = 999
torch.manual_seed(manual_seed)
torch.use_deterministic_algorithms(True)

#use the ants data as the datasets 
dataroot = 'hymenoptera_data/train'
#define the hyperparameters
workers = 2
batch_size = 128
image_size = 64
learning_rate = 2e-3
print(learning_rate)
beta1 = 0.5
epochs = 5

#nc number of channels in the training image, for mostly color images it 3
nc = 3 
#sixe of z latent vecor , size of the generator input
nz = 100 
#size of the feature maps in generator 
ngf = 64 
#size of feature maps in discriminator 
ndf = 64
ngpu = 0 

#define the transforms

try : 
    if os.path.isdir(dataroot) : 
        print(f'the file exist')
    else : 
        FileNotFoundError('the file does not exist')
except : 
    raise FileExistsError('file does not exist')
    
datasets = dset.ImageFolder(root= dataroot , 
                            transform= transforms.Compose([
                                transforms.Resize(image_size),
                                transforms.CenterCrop(image_size),
                                transforms.ToTensor(),
                                transforms.Normalize((0.5 , 0.5 , 0.5) , (0.5 , 0.5 ,0.5))
                            ])
                            )

#define the dataloader 
dataloader = torch.utils.data.DataLoader(datasets , batch_size , shuffle=True , num_workers=0)
device = torch.device("cuda:0" if(torch.cuda.is_available() and ngpu > 0)else 'cpu')
real_batch = next(iter(dataloader))
plt.figure(figsize=(8,8))
plt.axis('off')
#plt.imshow(np.transpose(vutils.make_grid(real_batch[0].to(device))[:64]).cpu())
#plt.show()
print(device)

mean = 0;
stdev = 0.02

#define the weight  initialization
def weight_init(m) : 
    classname  = m.__class__.__name__
    if classname.find('Convo') != -1 : 
        nn.init.normal_(m.weight.data , 0, stdev)
    elif  classname.find('BatchNorm') != -1 : 
        nn.init.normal_(m.weight.data , mean , stdev)
        nn.init.constant(m.bias.data , 0)


#the generator is designed to map the latent vector (z)
#the Generator for the dgans 
class NeuralGenerator(nn.Module) : 
    def __init__(self , ngpu): 
        super(NeuralGenerator , self).__init__()
        self.ngpu = ngpu
        self.main = nn.Sequential(
            # input is Z, for the latent vector going into a convolution
            nn.ConvTranspose2d( nz, ngf * 8, 4, 1, 0, bias=False),
            nn.BatchNorm2d(ngf * 8),
            nn.ReLU(True),
            # state size for the  4 x 4
            nn.ConvTranspose2d(ngf * 8, ngf * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 4),
            nn.ReLU(True),
            # state size for the 8 x 8``
            nn.ConvTranspose2d( ngf * 4, ngf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 2),
            nn.ReLU(True),
            # state size for the 16 x 16
            nn.ConvTranspose2d( ngf * 2, ngf, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf),
            nn.ReLU(True),
            # state size for the 32 x 32
            nn.ConvTranspose2d( ngf, nc, 4, 2, 1, bias=False),
            nn.Tanh()
            
        )
       
    def forward(self , input) : 
        return self.main(input)



NetGen = NeuralGenerator(ngpu).to(device)


#handle multiple gpu if needed 

if (device.type == 'cuda') and (ngpu > 1) :  
   NetGen = nn.DataParallel(NetGen , list(range(ngpu))) 
    
#apply the wiegh initaiization
NetGen.apply(weight_init)

print(NetGen)



#define the discriminator for the gan
class NeuralDiscriminator(nn.Module) : 
    def __init__(self , ngpu) :
        super(NeuralDiscriminator , self).__init__() 
        self.ngpu = ngpu
        self.main = nn.Sequential(
            # input is ``(nc) x 64 x 64``
            nn.Conv2d(nc, ndf, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            # state size. ``(ndf) x 32 x 32``
            nn.Conv2d(ndf, ndf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 2),
            nn.LeakyReLU(0.2, inplace=True),
            # state size. ``(ndf*2) x 16 x 16``
            nn.Conv2d(ndf * 2, ndf * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 4),
            nn.LeakyReLU(0.2, inplace=True),
            # state size. ``(ndf*4) x 8 x 8``
            nn.Conv2d(ndf * 4, ndf * 8, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 8),
            nn.LeakyReLU(0.2, inplace=True),
            # state size. ``(ndf*8) x 4 x 4``
            nn.Conv2d(ndf * 8, 1, 4, 1, 0, bias=False),
            nn.Sigmoid()
        ) 

    def forward(self , input) : 
        return self.main(input)


NetDsc = NeuralDiscriminator(ngpu).to(device)

NetDsc.apply(weight_init)
print(NetDsc)

#define the optimizer and losss function for the generator and discriminator each
criterion = nn.BCELoss()

#batch of latent vectors that will be used 
fixed_noise = torch.randn(64 , nz , 1 , 1 , device=device)

#establish convention for both real and fake image 
real_image = 1 
fake_image = 0 


optimizerGen = optim.Adam(NetGen.parameters() , learning_rate , betas=(beta1 , 0.999))
optimizerDsc = optim.Adam(NetDsc.parameters() , learning_rate , betas=(beta1 , 0.999) )


#let train the discriminator and generator
img_list = []
D_losses = []
G_lossses = []
iters = 0 

for epoch in range(epochs) : 
    for i , data in enumerate(dataloader , 0) :

        #update the discriminator network 

        NetDsc.zero_grad()
        real_cpu = data[0].to(device)
        print(f'real cpu : {real_cpu}')
        b_size = real_cpu.size(0)
        label = torch.full((b_size ,) , real_image , dtype=torch.float , device=device)

        #forward pass real batch
        output = NetDsc(real_cpu).view(-1)
        print(f'output : ${output}')
        #calcualate loss on all real batch 
        errDscReal = criterion(output , label)
        errDscReal.backward()
        D_x  = output.mean().item()


        #Train with all fake batch 
        #Generate batch of latent vectors
        noise = torch.randn(b_size , nz , 1 , 1 , device=device)

        #generate fake image using the generator 
        fakeGen = criterion(label , output)

        #calculate the gradient for  this batch 
        label.fill_(fake_image)
        output = NetDsc(fakeGen.detach()).view(-1)

        errDscFake = criterion(label , output)
        #calculate the gradient for this batch 
        errDscFake.backward()
        D_G_z1 = output.mean().item()
        #compute error as the sum over the  real and fake image 
        errD = errDscFake + errDscReal
        #update the gradient 
        optimizerDsc.step()


        #update the generator network 
        NetGen.zero_grad()
        label.fill_(real_image)
        output = NetDsc(fakeGen).view(-1)
        #calculate  the generator loss based on this output
        errG = criterion(output , label)
        errG.backward()

        D_G_z2 = output.mean().time()
        #update G 
        optimizerGen.step()

        #output training steps 
        if i % 50 == 0 : 
            print(f'epochs : {epoch} , num_epochs:{epochs } , {i} , d')


        #save the losses for plotting later 
        G_lossses.append(errG.item())
        D_losses.append(errD.item())

        #check how the generator is doing by saving g output on a fixed noise 
        if( iters % 500 == 0) or ((epoch == epochs - 1) and (i == len(dataloader) -1 )) : 
            with torch.no_grad() : 
                fake = NetGen(noise).detach().cpu()
                img_list.append(vutils.make_grid(fake_image , normalize=True))

        iters+= 1