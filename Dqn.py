# let use the ppo docs here for the  reinforce 
import torch
import torch.nn as nn 
from torch import functional as F 
import gymnasium as gym 
import numpy as np
import random
from dataclasses import dataclass
import argparse
from torchrl.data import ReplayBuffer

# this will be for the dqn network 
env = gym.make('CartPole-v1' , render_mode='human')

#define the hyperparameters
torch_deterministic:bool = True
save_model:bool = False
learning_rate:float = 1e-4 
#the starting and ending  place for the epilison 
start_e:float = 1
end_e = float = 0.05
seed:int = 1
gamma:int = 1

#define the device
device =  torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"

#the buffer size will be the number of times for the realy buffer
#because the rewards, action and the rest are staored there

#here will be using the ppo for the stuff 
#using the ppo here for the reinforcement learning
#create the environment    
def generate_env(capture_vid:bool   ,idx ,game_name): 
    def thunk() : 
        if capture_vid and idx == 0  : 
            env = gym.make('CartPole-v1' , render_mode = 'human')
            env = gym.wrappers.RecordVideo(env , f"videos/{game_name}")
           
        else :
            env = gym.make('CartPole-v1' , render_mode = 'human')
        env = gym.wrappers.RecordEpisodeStatistics(env)
        env._action_space.seed(seed)
        return env
    return thunk
print(generate_env(capture_vid=True ,idx=0 , game_name='okembs/game'))

# define the neural network this is the main network
class Qnetwork(nn.Module):
    def __init__(self , env) :
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(np.array(env.single_observation_space.shape).prod() , 120),
            nn.ReLU(),
            nn.Linear(120 , 84),
            nn.ReLU(),
            nn.Linear(84 , env.single_action_space.n)
        )
    def forward(self , x) :
        return self.network(x)
    
# the linear schedular for measuring the epilsion
def linear_sechedular(start_e,  end_e , duration:int , t:int) : 
    slope = (end_e - start_e) / duration
    return max(slope * t + start_e , end_e)

args = ''
#for modifyinf the seedlings 
random.seed(seed)
