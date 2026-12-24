# pimbrl-ppo-cart2pole
Two-pole cartpole swing-up in a custom Gymnasium environment, trained with PPO. Physics-informed model-based RL (Lagrangian neural network) in progress.

# Note
LNN is present in code and can be trained too, LNN network's loss has reached acceptable value.  
but LNN is not currently used as model. the training is completely done only using environment.  
My code or algorithm did not solve cart2pole.  

# About files
README.md has necessary information about each file  
env.py is .py file that creates cart2pole gym environment   
ppo.py is .py file that trains on env using ppo algorithm  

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
R upright = 

