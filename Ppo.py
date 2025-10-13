#using the torchRL for the reinforcement learning 
import warnings 
warnings.filterwarnings('ignore')
import torch
import numpy as np
import time
import multiprocessing
import torch 
from tensordict.nn import TensorDictModule
from tensordict.nn.distributions import NormalParamExtractor
from torch import nn
from torch import optim
import gymnasium as gym
from gymnasium.spaces import Box
from pathlib import Path
from tensordict import TensorDict
from torchrl.data import TensorDictReplayBuffer , LazyMemmapStorage , ReplayBuffer

num_cells:int  = 256 
lr:float= 3e-4 
max_grad_norm = 1 
frames_per_batch = 1000
total_frames = 100

#using the double dqn network

# the ppo parameters 
sum_batch_size = 64 
num_epocs = 100 
clip_epilson = ( 0.02 )
Gamma = 0.99
lmbda = 0.95 
entropy_eps = 1e-4


#define the environment 
env = gym.make('CartPole-v1' , render_mode='human')




#for preprocessing  the environment 







device =  torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"

#for defining the  agent 
class Agent : 
    def __init__(self  , state_dim , action_dim , save_dir):
        super().__init__(state_dim , action_dim , save_dir)
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.save_dir = save_dir


        #the agent neural net DNN to predict 
        self.net = AgentNet(self.state_dim , self.action_dim).to(device)
        self.explorationRate:int = 1
        self.exploration_rate_decay:float  = 0.999999875
        self.exploration_rate_min:float = 0.1
        self.curr_step:int = 1
        self.save_every:float = 5e5

        self.BatchSize = 2
        self.memory = TensorDictReplayBuffer(LazyMemmapStorage(10000 , device))

        # define  the hyperparameters
        self.optimisers = optim.Adam(self.net.parameters() , lr=0.00025)
        self.lossFn = torch.nn.SmoothL1Loss()
        self.gamma = 0.9999
         
         # min e
        self.burnin = 1e4 #min experiences before training
        self.learn_every = 3 #no of expreriences to update the q inline 
        self.sync_every:float = 1e4
    
        

    def act(self) : 
        if np.random.rand() < self.explorationRate : 
            action_idx = np.random.randint(self.action_dim)
        else : 
            state = state[0].__array__() if isinstance(state , tuple) else state.__array__()
            state = torch.tensor(state , device=device).unsqueeze(0)
            action_values = self.net(state , model='online')
            action_idx = torch.argmax(action_values , axis= 1).item()

        #decrease the exploration Rate 
        self.explorationRate *= self.exploration_rate_decay
        self.explorationRate = max(self.exploration_rate_min , self.exploration_rate_decay)

        #increment step 
        self.curr_step += 1
        return action_idx
        

    def cache(self , state, next_state , action,reward , done:bool) : 

        def first_if_tuple(x) : 
            return x[0] if isinstance(x , tuple) else x 
        state = first_if_tuple(next_state)

        state = torch.tensor(state)
        next_state  = torch.tensor(state)
        action = torch.tensor([action])
        reward = torch.tensor([reward])
        done = torch.tensor([done])

        #append the memory 
        self.memory.add(TensorDict({state: 'state',
                                    next_state: 'next_state',
                                    action: 'action',
                                    reward: 'reward',
                                    done: 'done'
                                    } , batch_size= []))

        pass 

    def recall(self) : 
        #retreive batch of memory from the recall 
        batch = self.memory.sample(self.BatchSize).to(self.device)
        state , next_state , action , reward , done  = (batch.get(key) for key in ('state' , 'next_state' , 'action' , 'reward' , 'done'))
        return state , next_state , action.squeeze() , reward.squeeze() , done.squeeze()
    
    def learn(self) : 
        if self.curr_step % self.sync_every == 0 : 
            self.sync_Q_target()
        if self.curr_step % self.save_every == 0 : 
            self.Save()
        if self.curr_step < self.burnin : 
            return None 
        
        #sample from the memory
        state , next_state , action , done , reward  = self.recall()

        #get the estimate 
        td_estimate  = self.td_estimate(state , action)

        #get the td_target 
        td_target = self.td_target(reward, next_state , done)

        #propagate  loss through the q_online 
        loss_fn = self.optimize_Q_online(td_target , td_estimate)
        return (td_target.mean().item() , loss_fn)


      # the function for  the estimate
    def td_estimate(self , state , action) : 
        current_Q = self.net(state , model='online')[np.arange( 0 , self.BatchSize) , action] #Q (s , a)
        return current_Q
    
      # the function for the td_target
    @torch.no_grad()
    def td_target(self, reward , next_state , done) : 
        next_state_Q = self.net(next_state, model="online")
        best_action = torch.argmax(next_state_Q)
        next_Q = self.net(next_state , model="target")[
            np.arange(0 , self.BatchSize),best_action
        ]
        return (reward + (1 - done.float()) * self.gamma * next_Q) 


    def optimize_Q_online(self , td_estimate , td_target) : 
        loss = self.lossFn(td_estimate , td_target)
        self.optimisers.zero_grad()
        loss.backward()
        self.optimisers.step()
        return loss.item()
        
    def sync_Q_target(self) : 
        self.net.target.load_state_dict(self.net.online.state_dict())

    def Save(self) : 
        save_path = (self.save_dir / f'mario neuralNetwork {int(self.curr_step // self.save_every)}.chkpt')
        torch.save(dict(model=self.net.state_dict() , exploration_rate =self.explorationRate) , save_path)
        print(f"model saved to {save_path} at step {self.curr_step}")





# the agent neural network 
class AgentNet(nn.Module) : 
    def __init__(self, input_dim , output_dim):
        super().__init__()
        c , h , w = input_dim

        if h != 84 : 
            raise ValueError(f'expecting input  of height : 84 got : {h}')
        elif w != 84 : 
            raise ValueError(f'expecting input of  width : 84  got : {w}')
        else : 
            print('non of the  value not found')

        self.online = self.build_cnn(c , output_dim)
        print(self.online)
        self.target = self.build_cnn(c , output_dim)
        self.target.load_state_dict(self.online.state_dict())

        # the target parameters are frozen 
        for p in self.target.parameters() : 
            p.requires_grad = False


    def forward (self , input , model:str) : 
        if model == 'online' : 
            print(f'the agent model is online : {model}')
            return self.online(input)
        elif model == 'target' : 
            print(f"the agent model is the target : {model}")
            return self.target(input)
        
      #define the build cnn module
    def build_cnn(self , c , outputdim) : 
        return nn.Sequential(
            nn.Conv2d(in_channels=c , out_channels=32 , kernel_size=8 , stride=4),
            nn.ReLU(),
            nn.Conv2d(in_channels=32 , out_channels=64 , kernel_size=4 , stride=2),
            nn.ReLU(),
            nn.Conv2d(in_channels=64 , out_channels=64 , kernel_size=3 , stride=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(3136 , 512),
            nn.ReLU(),
            nn.Linear(512 , outputdim)
        )




# using  the logger 
class MetricLogger : 
    def __init__(self , save_dir):
        self.save_dir = save_dir / "log"
        with open(self.save_dir , 'w') as  lf : 
            lf.write(
                 f"{'Episode':>8}{'Step':>8}{'Epsilon':>10}{'MeanReward':>15}"
                f"{'MeanLength':>15}{'MeanLoss':>15}{'MeanQValue':>15}"
                f"{'TimeDelta':>15}{'Time':>20}\n"
            )

        self.ep_rewards_plot = save_dir / "rewards_plot.jpg"
        self.ep_lengths_plot = save_dir / "length_plot.jpg"
        self.ep_avg_losses_plot = save_dir / "loss_plot.jpg"
        self.ep_avg_qs_plot = save_dir / "q_plot.jpg"


        # for the metric history data
        self.ep_rewards = []
        self.ep_length = []
        self.avg_loss = []
        self.avg_qs = []


        #moving averages , added for  every call to record 
        self.moving_avg_ep_rewards = []
        self.moving_avg_ep_length = []
        self.moving_avg_loss = []
        self.moving_avg_qs = []

        # the current metric 
        self.init_episode()

        #timing 
        self.record_time = time.time()

    def log_step(self, rewards , loss , q) : 
        self.curr_ep_reward += rewards
        self.curr_ep_length += 1 
        if loss : 
            self.curr_ep_reward +=1 
            self.curr_ep_q += q 
            self.curr_ep_loss_length +=1

    def  log_episode(self) : 
        pass 





# loop in for training 

save_dir = Path("checkpoints")
agent = Agent(state_dim=(4 , 84 , 84) , action_dim=env.action_space , save_dir=save_dir)
episodes = 40 

for i in range(episodes) : 
    state = env.reset()

    #play the game 
    while True : 

        #run the agent
        action = agent.act(state)

        #agent performs the action
        state , next_state , reward ,  trunc , info , done = env.step(action)

        #cache  its action for it to remeber 
        agent.cache(next_state , action , reward , trunc)

        #learn
        q , loss = agent.learn()

        #update state 
        state = next_state

        #check end of the game 
        if done or info['flag_get'] : 
            break

        if (i % 20 == 0) or (i == episodes - 1) : 
            print('record thier rubbish')
        