# reinforcement learning using the DQN network

import gymnasium as gym
import math 
import random
import  torch.nn as nn
import torch
import  torch.nn.functional as F
import matplotlib.pyplot as plt
import matplotlib
import torch.optim as optim
from collections import namedtuple , deque
env = gym.make('CartPole-v1' , render_mode="human")
print(f"observation space : {env.observation_space}")
print(f"action space : {env.action_space}")
env.close()

is_python = 'inline' in matplotlib.get_backend()
if is_python : 
    from IPython import display
Transition = namedtuple('Transition' ,('state' , 'action' , 'next_state'  ,'reward'))


class ReplayMemory(object):
    def __init__(self, capactiy) : 
        self.memory = deque([]  , maxlen=capactiy)

    def push(self , *args) : 
        return self.memory.append(Transition(*args))

    def sample(self , batch_size) : 
        return random.sample(self.memory , batch_size)
    
    def _len(self) : 
        return len(self.memory)
    
device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"

class DQN(nn.Module) : 
    def __init__(self, n_observation , n_actions):
        super(DQN , self).__init__()
        self.layer1 = nn.Linear(n_observation , 128)
        self.layer2 = nn.Linear(128 , 128)
        self.layer3 = nn.Linear(128 , n_actions)
        
    def forward(self , x) : 
        x = F.relu(self.layer1(x))
        x = F.relu(self.layer2(x))
        return self.layer3(x)


# hyperparameters and batch size 
# the batch_size should b 128  but let me make it 64
Batch_size = 64
Gamma = 0.99
Eps_start = 0.9
Eps_stop = 0.01
Eps_decay = 2500 
Tau = 0.005 
learning_rate = 3e-4

n_actions = env.action_space.n 

state , info = env.reset()
n_observation = len(state)


policy_net = DQN(n_observation , n_actions).to(device)
target_net = DQN(n_observation , n_actions).to(device)


optimizers = optim.AdamW(policy_net.parameters() , learning_rate , amsgrad=True)
memory = ReplayMemory(1000)
print( ' memory sample is :  ' ,memory.sample(10))

steps_done = 0 

def select_action(state) : 
    global steps_done
    sample = random.random()
    eps_threshold = Eps_stop + (Eps_start - Eps_stop) * \
        math.exp(-1. * steps_done / Eps_decay)
    steps_done += 1
    if sample > eps_threshold : 
        with torch.no_grad() : 
            return policy_net(state).max(1).indices.view(1 , 1)
    else : 
        return torch.tensor([[env.action_space.sample()]] , device=device ,dtype=torch.long)
    
episode_duration = []


# a function to show the durations 
def show_durations(show_result:bool = False) :
    plt.figure(1)
    durations_t = torch.tensor(episode_duration , dtype=torch.float)
    if  show_result : 
        plt.title('result')
    else : 
        plt.clf()
        plt.title('Training')
        plt.xlabel('episode')
        plt.ylabel('duration')

        if len(durations_t) >= 100 :
            means = durations_t.unfold(0 , 100 , 1).mean(1).view(-1)
            means = torch.cat(torch.zeros(99) , means)
            plt.plot(means.numpy())

            plt.pause(0.001)
            if is_python : 
                if not show_result : 
                    display.display(plt.gcf())
                    display.clear_output(wait=True)
                else : 
                    display.display(plt.gcf())


print(show_durations(True))



def optimize_model() :
    if 0 < Batch_size : 
        transitions = memory.sample(0)
        print(transitions)
        batch = Transition(*zip(*transitions))

        non_final_mask = torch.tensor(tuple(map(lambda s : s is not  None , batch.next_state)) , device=device , dtype=torch.long)
        non_final_next_state = torch.cat([s for s  in batch.next_state if s is not None])

        state_batch = torch.cat(batch.state)
        action_batch = torch.cat(batch.action)
        reward_batch = torch.cat(batch.reward)


        #the state action values 
        state_action_values = policy_net(state_batch).gather(1 , action_batch)

        next_state_values = torch.zeros(Batch_size , device=device)
        with torch.no_grad() : 
            next_state_values[non_final_mask] = target_net(non_final_next_state).max(1).values()

            #compute the expected Q values
            expected_state_action_values = (next_state_values * Gamma) + reward_batch

            #compute the huber loss 
            criterion = nn.SmoothL1Loss()
            loss = criterion(state_action_values , expected_state_action_values.unsqueeze(1))
        

            #optimsise the model
            optimizers.zero_grad()
            loss.backward()

            #in place clippings 
            torch.nn.utils.clip_grad_value_(policy_net.parameters() , 100)
            optimizers.step()





#training the model

if torch.cuda.is_available() or torch.backends.mps.is_available():
    num_episodes = 600
else:
    num_episodes = 50

for i_episode in range(num_episodes):
    # Initialize the environment and get its state
    state, info = env.reset()
    state = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
    for t in range(1 , 100):
        action = select_action(state)
        observation, reward, terminated, truncated, _ = env.step(action.item())
        reward = torch.tensor([reward], device=device)
        done = terminated or truncated

        if terminated:
            next_state = None
        else:
            next_state = torch.tensor(observation, dtype=torch.float32, device=device).unsqueeze(0)

        # Store the transition in memory
        memory.push(state, action, next_state, reward)

        # Move to the next state
        state = next_state

        # Perform one step of the optimization (on the policy network)
        optimize_model()

        # Soft update of the target network's weights
        # θ′ ← τ θ + (1 −τ )θ′
        target_net_state_dict = target_net.state_dict()
        policy_net_state_dict = policy_net.state_dict()
        for key in policy_net_state_dict:
            target_net_state_dict[key] = policy_net_state_dict[key]*Tau + target_net_state_dict[key]*(1-Tau)
        target_net.load_state_dict(target_net_state_dict)

        if done:
            episode_duration.append(t + 1)
            show_durations()
            break

print('Complete')
show_durations(show_result=True)
plt.ioff()
plt.show()
           