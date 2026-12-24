alpha_LNN = 0.001
alpha_t = 0.0003

def replay_buffer(state, action, reward, next_state, done, del_t, i_next_state, capacity=102400):
    if len(store) >= capacity:
        store.popleft()

    store.append((state, action, reward, next_state, done, del_t, i_next_state))


policy_fc1 = nn.Linear(8, 128)
policy_fc2 = nn.Linear(128, 128)

mean_head = nn.Linear(128, 1)
sd_head = nn.Linear(128, 1)

obs_scale = torch.tensor([1, 1, 1, 1, 1, 0.2, 0.1, 0.1])

def policy_network(state):
    state = torch.as_tensor(state, dtype=torch.float32) * obs_scale

    x = torch.relu(policy_fc1(state))
    x = torch.relu(policy_fc2(x))

    mean = 3.0 * torch.tanh(mean_head(x) / 3.0)
    sd = 0.2 + 0.8 * torch.sigmoid(sd_head(x))

    return mean, sd

def sample(mean, sd):
    dist = Normal(mean, sd)
    raw_action = dist.sample()
    action = torch.tanh(raw_action)
    return action.item(), raw_action.item()

class ScaleObs(nn.Module):
    def forward(self, state):
        return state * obs_scale

critic_online = nn.Sequential(
    ScaleObs(),
    nn.Linear(8, 256),
    nn.ReLU(),
    nn.Linear(256, 256),
    nn.ReLU(),
    nn.Linear(256, 1)
)

critic_target = copy.deepcopy(critic_online)
critic_optimizer = torch.optim.Adam(critic_online.parameters(), lr=0.001)


def critic_network(state, next_state, reward, done, gamma):

    state = torch.as_tensor(state, dtype=torch.float32)
    next_state = torch.as_tensor(next_state, dtype=torch.float32)
    reward = torch.as_tensor(reward, dtype=torch.float32)

    V_state = critic_online(state)

    with torch.no_grad():
        V_next_state = critic_target(next_state)

        del_t = (
            reward
            + gamma * (1 - float(done)) * V_next_state
            - V_state.detach()
        )

    return del_t.detach()

def soft_update(tau):
    with torch.no_grad():
        for target_param, online_param in zip(
            critic_target.parameters(),
            critic_online.parameters()
        ):
            target_param.data.copy_(
                tau * online_param.data +
                (1 - tau) * target_param.data
            )


# L(q) network
mass_net = nn.Sequential(
    nn.Linear(3, 128),
    nn.Tanh(),
    nn.Linear(128, 128),
    nn.Tanh(),
    nn.Linear(128, 6)
)

# V(q) network
potential_net = nn.Sequential(
    nn.Linear(3, 128),
    nn.Tanh(),
    nn.Linear(128, 128),
    nn.Tanh(),
    nn.Linear(128, 1)
)

dt = 0.01
force_scale = 10.0

# Joint optimizer
lnn_optimizer = torch.optim.Adam(
    list(mass_net.parameters()) +
    list(potential_net.parameters()),
    lr=alpha_LNN
)


def mass_matrix(q):

    p = mass_net(q)

    L = torch.stack([
        torch.stack([F.softplus(p[0]) + 1e-4, torch.zeros_like(p[0]), torch.zeros_like(p[0])]),
        torch.stack([p[1], F.softplus(p[2]) + 1e-4, torch.zeros_like(p[0])]),
        torch.stack([p[3], p[4], F.softplus(p[5]) + 1e-4])
    ])

    return L @ L.T


def acceleration(q, v, force):

    if not q.requires_grad:
        q = q.detach().requires_grad_(True)

    M = mass_matrix(q)
    V = potential_net(q).squeeze()

    dM = torch.autograd.functional.jacobian(
        mass_matrix, q, create_graph=True
    )

    dV = torch.autograd.grad(
        V, q, create_graph=True
    )[0]

    dp_dq = torch.autograd.functional.jacobian(
        lambda z: mass_matrix(z) @ v,
        q,
        create_graph=True
    )

    convective = dp_dq @ v

    dL_dq = torch.stack([
        0.5 * v @ dM[:, :, i] @ v - dV[i]
        for i in range(3)
    ])

    tau = torch.stack([
        force,
        torch.zeros_like(force),
        torch.zeros_like(force)
    ])

    rhs = tau + dL_dq - convective

    return torch.linalg.solve(M, rhs)


def LNN_network(state, action):

    state = torch.as_tensor(state, dtype=torch.float32)

    x = state[0]
    q2 = torch.atan2(state[2], state[1])
    q3 = torch.atan2(state[4], state[3])

    q = torch.stack([x, q2, q3])
    v = state[5:8]

    force = torch.clamp(
        torch.as_tensor(action, dtype=torch.float32).reshape(()),
        -1.0, 1.0
    ) * force_scale

    def dynamics(y):

        q = y[:3]
        v = y[3:]

        a = acceleration(q, v, force)

        return torch.cat([v, a])

    y = torch.cat([q, v])

    k1 = dynamics(y)
    k2 = dynamics(y + 0.5 * dt * k1)
    k3 = dynamics(y + 0.5 * dt * k2)
    k4 = dynamics(y + dt * k3)

    y_next = y + (dt / 6.0) * (
        k1 + 2*k2 + 2*k3 + k4
    )

    q_next = y_next[:3]
    v_next = y_next[3:]

    imaginary_next_state = torch.stack([
        q_next[0],
        torch.cos(q_next[1]),
        torch.sin(q_next[1]),
        torch.cos(q_next[2]),
        torch.sin(q_next[2]),
        v_next[0],
        v_next[1],
        v_next[2]
    ])

    return imaginary_next_state


def update_LNN_network(store):

    batch = list(store)[-256:]

    states = torch.stack([
        torch.as_tensor(t[0], dtype=torch.float32)
        for t in batch
    ])

    actions = torch.stack([
        torch.as_tensor(t[1], dtype=torch.float32).reshape(())
        for t in batch
    ])

    actual_next_states = torch.stack([
        torch.as_tensor(t[3], dtype=torch.float32)
        for t in batch
    ])

    lnn_optimizer.zero_grad()

    predicted_next_states = torch.stack([
        LNN_network(states[i], actions[i])
        for i in range(256)
    ])

    loss = F.mse_loss(
        predicted_next_states,
        actual_next_states
    )

    loss.backward()

    lnn_optimizer.step()

    return loss.item()

def update_critic_network():
    newest = len(store)
    idx = np.random.randint(max(0, newest - 20000), newest, size=128)
    batch = [store[k] for k in idx]

    states = torch.stack([torch.as_tensor(t[0], dtype=torch.float32) for t in batch])
    rewards = torch.tensor([t[2] for t in batch], dtype=torch.float32)
    next_states = torch.stack([torch.as_tensor(t[3], dtype=torch.float32) for t in batch])
    dones = torch.tensor([t[4] for t in batch], dtype=torch.float32)

    V_state = critic_online(states).squeeze(-1)
    with torch.no_grad():
        target = rewards + gamma * (1 - dones) * critic_target(next_states).squeeze(-1)

    loss = F.mse_loss(V_state, target)
    critic_optimizer.zero_grad()
    loss.backward()
    critic_optimizer.step()
    soft_update(tau)

policy_optimizer = torch.optim.Adam(
    list(policy_fc1.parameters()) +
    list(policy_fc2.parameters()) +
    list(mean_head.parameters()) +
    list(sd_head.parameters()),
    lr=alpha_t
)

def log_prob_squashed(mean, std, u):
    return (Normal(mean, std).log_prob(u)
            - 2 * (np.log(2.0) - u - F.softplus(-2 * u))).sum(-1)

def ppo_update(rollout, lam=0.95, clip=0.2, epochs=10, batch_size=256):
    states = torch.as_tensor(np.array([t[0] for t in rollout]), dtype=torch.float32)
    next_states = torch.as_tensor(np.array([t[3] for t in rollout]), dtype=torch.float32)
    rewards = torch.tensor([t[2] for t in rollout], dtype=torch.float32)
    terms = torch.tensor([t[4] for t in rollout], dtype=torch.float32)
    u = torch.tensor([t[7] for t in rollout], dtype=torch.float32).unsqueeze(-1)
    ends = [t[8] for t in rollout]

    with torch.no_grad():
        values = critic_online(states).squeeze(-1)
        deltas = (rewards
                  + gamma * (1 - terms) * critic_online(next_states).squeeze(-1)
                  - values)
        adv = torch.zeros_like(deltas)
        running = 0.0
        for k in reversed(range(len(rollout))):
            if ends[k]:
                running = 0.0
            running = deltas[k] + gamma * lam * running
            adv[k] = running
        returns = adv + values                 # critic targets
        explained = 1 - (returns - values).var() / (returns.var() + 1e-8)
        adv = (adv - adv.mean()) / (adv.std() + 1e-5)
        old_logp = log_prob_squashed(*policy_network(states), u)

    params = [p for g in policy_optimizer.param_groups for p in g["params"]]

    for _ in range(epochs):
        for idx in torch.randperm(len(rollout)).split(batch_size):
            # actor
            mean, std = policy_network(states[idx])
            ratio = torch.exp(log_prob_squashed(mean, std, u[idx]) - old_logp[idx])
            surrogate = torch.min(ratio * adv[idx],
                                  torch.clamp(ratio, 1 - clip, 1 + clip) * adv[idx])
            u_new = mean + std * torch.randn_like(mean)
            entropy = -log_prob_squashed(mean, std, u_new)
            actor_loss = -surrogate.mean() - 0.005 * entropy.mean()

            policy_optimizer.zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=0.5)
            policy_optimizer.step()

            # critic
            critic_loss = F.mse_loss(critic_online(states[idx]).squeeze(-1), returns[idx])
            critic_optimizer.zero_grad()
            critic_loss.backward()
            critic_optimizer.step()

    print(f"   PPO update | critic explained variance {explained.item():.2f}")


env = gym.make("Cart2Pole-v0")
eval_env = gym.make("Cart2Pole-v0", render_mode="human")

video_env = gym.wrappers.RecordVideo(
    gym.make("Cart2Pole-v0", render_mode="rgb_array"),
    video_folder="cart2pole_videos",
    episode_trigger=lambda episode_id: True,
    name_prefix="cart2pole"
)

capacity = 102400
minibatches = 16
L_minibatches = 256
tau = 0.01
gamma = 0.995
alpha_w = 0.005

episodes = 10000
max_steps = 1000
store = deque()
reward_history = []

env.reset()

total_transitions = 0
episode_buffer = []

def visualize_training():
    state, _ = eval_env.reset()
    total_reward = 0

    with torch.no_grad():
        for step in range(1000):
            mean, sd = policy_network(state)

            # Deterministic action: no sampling noise
            action = torch.tanh(mean).item()

            next_state, reward, terminated, truncated, _ = repeat_step(eval_env, action)

            total_reward += reward
            state = next_state

            if terminated or truncated:
                break

    print(
        f"Visualization | Steps: {step + 1} | "
        f"Reward: {total_reward:.2f}"
    )

def record_video():
    state, _ = video_env.reset()

    with torch.no_grad():
        for step in range(1000):
            mean, sd = policy_network(state)
            action = torch.tanh(mean).item()

            next_state, reward, terminated, truncated, _ = repeat_step(
                video_env, action
            )

            state = next_state

            if terminated or truncated:
                break

    print(f"Video recorded | Steps: {step + 1}")

ACTION_REPEAT = 4
rollout = []

def repeat_step(environment, action):
    total_reward = 0.0
    for _ in range(ACTION_REPEAT):
        next_state, reward, terminated, truncated, info = environment.step(action)
        total_reward += reward
        if terminated or truncated:
            break
    return next_state, total_reward, terminated, truncated, info

for i in range(episodes):
    state, _ = env.reset()
    episode_buffer.clear()
    g = 0
    both_up = 0
    for j in range(max_steps):
        mean, sd = policy_network(state)                #convert to torch tensor in def     
        action, raw_action = sample(mean, sd)

        next_state, raw_reward, terminated, truncated, info = repeat_step(env, action)
        reward = raw_reward / ACTION_REPEAT   # used for learning
        done = terminated or truncated

        del_t = 0
        #i_next_state = LNN_network(state, action)
        i_next_state = 0

        replay_buffer(state, action, reward, next_state, terminated, del_t, i_next_state)
        episode_buffer.append((state, action, reward, next_state, terminated, del_t, i_next_state, raw_action))
        rollout.append((state, action, reward, next_state, terminated,
                        del_t, i_next_state, raw_action, done))
        total_transitions += 1

        #if len(store) >= L_minibatches and total_transitions % L_minibatches == 0:
            #loss = update_LNN_network(store)
            #print(loss)

        g += raw_reward
        _, q2, q3 = env.unwrapped.state[:3]
        both_up += int(np.cos(q2) > 0.9 and np.cos(q2 + q3) > 0.9)

        if done:
            print("Steps:", env.unwrapped.t, "Terminated:", terminated, "Truncated:", truncated)
            if len(rollout) >= 4096:
                ppo_update(rollout)
                rollout.clear()
            if i % 10 == 0:
                with torch.no_grad():
                    mu, sd = policy_network(np.array([t[0] for t in episode_buffer]))
                    V0 = critic_online(torch.tensor(episode_buffer[0][0])).item()
                G0 = sum(gamma**k * t[2] for k, t in enumerate(episode_buffer))
                
                print(f"   |mu| {mu.abs().mean():.2f}  V0 {V0:.2f}  G0 {G0:.2f}")
                print("   sd", round(sd.mean().item(), 2))
            break

        state = next_state
        print("episode:", i, "reward:", round(g), "both up (s):", round(both_up * 0.04, 2))

    if (i + 1) >= 1500 and (i + 1) % 100 == 0:
        print(f"Visualizing after episode {i + 1}")
        visualize_training()

    if (i + 1) > 1500 and (i + 1) % 500 == 0:
        print(f"Recording video after episode {i + 1}")
        record_video()

    reward_history.append(g)
    
######## SAVE WEIGHTS
torch.save({"fc1": policy_fc1.state_dict(), "fc2": policy_fc2.state_dict(),
            "mean": mean_head.state_dict(), "sd": sd_head.state_dict(),
            "critic": critic_online.state_dict()}, "ppo_checkpoint.pt")
print("Model saved")


#############################plot
import matplotlib.pyplot as plt

plt.figure(figsize=(10, 5))
plt.plot(range(1, len(reward_history) + 1), reward_history)
plt.xlabel("Episode")
plt.ylabel("Total Reward")
plt.title("PPO Training Reward - pimbrl")
plt.grid(True)
plt.tight_layout()
plt.savefig("pimbrl_reward.png", dpi=300)
plt.close()

env.close()
eval_env.close()
video_env.close()

##################################################################
import numpy as np, torch

def episode(act_fn):
    s, _ = env.reset()
    S, R, S2, T = [], [], [], []
    for _ in range(1000):
        s2, r, term, trunc, _ = env.step(act_fn(s))
        S.append(s); R.append(r); S2.append(s2); T.append(term)
        s = s2
        if term or trunc:
            break
    return np.array(S), np.array(R), np.array(S2), np.array(T)

# 1) What do fixed actions score?
for u in (1.0, -1.0, 0.0):
    S, R, _, _ = episode(lambda s: u)
    print(f"1) action {u:+.0f}: steps {len(R)}, return {R.sum():.3f}")

# 2) Is the actor saturated?
with torch.no_grad():
    S, R, S2, T = episode(lambda s: sample(*policy_network(s)))
    mu, sd = policy_network(S)
    a = torch.tanh(torch.distributions.Normal(mu, sd).sample())
    rebuilt = torch.atanh(a.clamp(-1 + 1e-6, 1 - 1e-6))
print(f"2) mean |mu| {mu.abs().mean():.1f}, mean sd {sd.mean():.2f}, "
      f"|a|>0.99: {(a.abs() > 0.99).float().mean():.0%}, "
      f"max rebuilt raw action {rebuilt.abs().max():.2f}")

# 3) Does the critic predict the return?
G, acc = np.zeros(len(R)), 0.0
for t in reversed(range(len(R))):
    acc = R[t] + gamma * acc
    G[t] = acc
with torch.no_grad():
    V = critic_online(torch.tensor(S)).squeeze(-1).numpy()
    V2 = critic_target(torch.tensor(S2)).squeeze(-1).numpy()
delta = R + gamma * (1 - T) * V2 - V
print(f"3) V(start) {V[0]:.3f} vs actual {G[0]:.3f}, "
      f"mean |V-G| {np.abs(V - G).mean():.3f}, delta>0: {(delta > 0).mean():.0%}")

# 4) How much training has the critic had?
n = total_transitions // minibatches
print(f"4) {n} critic updates, about {n * 64} of {total_transitions} transitions used")
