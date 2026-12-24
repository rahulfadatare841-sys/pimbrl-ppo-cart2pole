# pimbrl-ppo-cart2pole
Two-pole cartpole swing-up in a custom Gymnasium environment, trained with PPO. Physics-informed model-based RL (Lagrangian neural network) in progress.

# Note
LNN is present in code and can be trained too, LNN network's loss has reached acceptable value.  
but LNN is not currently used as model. the training is completely done only using environment. 
LNN reached an acceptable loss when trained.  
My code or algorithm did not solve cart2pole.  

# About files
README.md has necessary information about each file  
env.py is .py file that creates cart2pole gym environment   
ppo.py is .py file that trains on env using ppo algorithm  
report.md has final results

# About Environment
## environment discription:
name: Cart2Pole-v0  
Objective: Keep both pendulums upright while maintaining the cart near the centre of the track and controlling angular velocities.  
Numerical integration: Fourth-order Runge–Kutta (RK4).  
Framework: Gymnasium.  
## physical parameters:
cart mass: 1kg  
mass of each pendulum: 0.1kg  
length of each pendulum: 1m  
g = 9.8  
maximum force: 10N  
integration timestep dt = 0.01s  
cart x position limit: +-2m  
ang velocity limit: 10rad/s  

## generalised coordinates:
x = horizontal cart position
q2 = 1st pendulum angle from +y axis
q3 = 2nd pendulum angle from +y axis

## State and observation and action space:
State: [x, q2, q3, xdot, q2dot, q3dot]  
observation_space: [x, cosq2, sinq2, cosq3, sinq3, xdot, q2dot, q3dot]  
a = [-1, 1] , continous action space
F = 10a

## Reward function:
reward r = (R upright) * (R velocity) * (R center)  
R upright: evaluates orientation of both pendulums (line 137 in env.py)  
R velocity: ensures both pendulums have suffeciently small velocities for reward   
R center: The tolerance function is Gaussian-shaped and decreases as the cart moves away from the centre.  
all the R lie in 0 to 1  
reward r lie in 0 to 1  
max reward per episode: 1000

## episode termination:
1- cart moves beyond +-2m from center  
2- 1000 steps completed  

1000 x 0.01 = 10 seconds

## Initial state:
cart at rest, pendulums are hanging down  
small noise of student t distribution with 3 dof in initial state  


# Training 
## info 
for each episode env is reset  
1000 is maximum number of steps in one episode  
rollout = [] : a empty list used to store (state, action, reward, next_state, terminated, del_t, i_next_state, raw_action, done) tuple  
where done = terminated or truncated (represents the boundary or last step of a environment)  
raw_action is the action sampled from policy network  
tanh squashing to raw_action gives action which lies in range -1 to 1  
i_next_state is currently not used in this code and represents a dummy zero. This will be used when we use LNN as model to predict imaginary_next_state  
action repeat = 4 (one single action is used for 4 steps, next_state is actually not next state its the state after one same action is performed for 4 steps)  
policy network outputs gaussian distribution (mean and sd)  
TD(0) error is used  
GAE(lambda) advantage  
soft update on critic offline network  
trained on 10,000 episodes  

## Workflow
starting with random weights. 
tuples (state, action, reward, next_state, terminated, del_t, i_next_state, raw_action, done) are stored in rollout[] until episode is finished with 4096+ transitions
next weight updates of actor and critic network is done as follows:  
V(St) and V(St+1) is predicted using online and offline critic networks for all the transitions in rollout[]  
TD error (deltas) is calculated for all the transitions in rollout 
δ_t = r_t + γ(1 - done) V_target(s_{t+1}) - V_online(s_t)  
GAE(lamda) advantage is calculated for all the transitions  
then advantage is normalised  
log probablities of all the actions in rollout using current weights of policy network is calculated and stored as old log probability  
critic target = Rt + V(St) is calculated for each transition
## weight updates of actor and critic:
ten epochs are run  
each loop shuffles rollouts indexes  
4096+ transitions are divided in minibatches of 256  
weight update is done for each minibatch and each epoch
The actor weights are updated using the PPO clipped surrogate objective  
clipping restricts excessively large policy updates to maintain training stability  
An entropy term encourages exploration  
critic loss is calculated for minibatch using critic targets
and then backpropogation
both actor and critic network are updated with adam optimizer


