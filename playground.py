import gymnasium as gym
from rich import inspect
from rich.pretty import pprint
from gymnasium.spaces import Discrete
from typing import cast 
import numpy as np
from collections import defaultdict
from tqdm import tqdm

learning_rate = 1        # How fast to learn (higher = faster but less stable)
n_episodes = 100_000_0        # Number of hands to practice
start_epsilon = 1.0         # Start with 100% random actions
epsilon_decay = start_epsilon / (n_episodes / 2)  # Reduce exploration over time
final_epsilon = 0.1    

class BlackjackAgent:
    def __init__(
        self,
        env: gym.Env,
        learning_rate: float,
        initial_epsilon: float,
        epsilon_decay: float,
        final_epsilon: float,
        discount_factor: float = 0.95,
    ):
        """Initialize a Q-Learning agent.

        Args:
            env: The training environment
            learning_rate: How quickly to update Q-values (0-1)
            initial_epsilon: Starting exploration rate (usually 1.0)
            epsilon_decay: How much to reduce epsilon each episode
            final_epsilon: Minimum exploration rate (usually 0.1)
            discount_factor: How much to value future rewards (0-1)
        """
        self.env = env

        # Q-table: maps (state, action) to expected reward
        # defaultdict automatically creates entries with zeros for new states
        self.action_space: Discrete = cast(Discrete, env.action_space)
        self.q_values = defaultdict(lambda: np.zeros(env.action_space.n))

        self.as_num = defaultdict(lambda: np.zeros(env.action_space.n))
        self.returns = defaultdict(lambda: np.zeros(env.action_space.n))

        self.lr = learning_rate
        self.discount_factor = discount_factor  # How much we care about future rewards

        # Exploration parameters
        self.epsilon = initial_epsilon
        self.epsilon_decay = epsilon_decay
        self.final_epsilon = final_epsilon

        # Track learning progress
        self.training_error = []

    def get_action(self, obs: tuple[int, int, int]) -> int:
        """Choose an action using epsilon-greedy strategy.

        Returns:
            action: 0 (stand) or 1 (hit)
        """
        # With probability epsilon: explore (random action)
        if np.random.random() < self.epsilon:
            return self.env.action_space.sample()

        # With probability (1-epsilon): exploit (best known action)
        else:
            return int(np.argmax(self.q_values[obs]))

    def get_action_test(self, obs: tuple[int, int, int]) -> int:
        return int(np.argmax(self.q_values[obs]))



    def monte_carlo(self):
        """Monte Carlo implement """

        

        # train q values
        for n in tqdm(range(self.env.length_queue.maxlen)):
            obs, info = self.env.reset()
            done = False
            trajectory = []
            g = 0.0

            # one epsiode
            while not done:
                action = self.get_action(obs)
                nxt_obs, reward, terminated, truncated, info = self.env.step(action)
                r = float(reward)
                trajectory.append((obs, action, r))
                g += r
                done = terminated or truncated
                obs = nxt_obs

            g = 0.0
            for obs_t, action_t, reward_t in reversed(trajectory):
                g = reward_t + self.lr * g
                self.returns[obs_t][action_t] += g
                self.as_num[obs_t][action_t] += 1
                self.q_values[obs_t][action_t] = (
                    self.returns[obs_t][action_t] / self.as_num[obs_t][action_t]
                )

            
            self.decay_epsilon()

        # test 
        total_rewards = []
        for n in tqdm(range(10000)):
            obs, info = self.env.reset()
            done = False
            trajectory = []
            g = 0.0
        
            # one epsiode
            while not done:
                action = self.get_action_test(obs)
                nxt_obs, reward, terminated, truncated, info = self.env.step(action)
                r = float(reward)
                trajectory.append((obs, action, r))
                g += r
                done = terminated or truncated
                obs = nxt_obs
        
        
            total_rewards.append(g)
        win_rate = np.mean(np.array(total_rewards) > 0)
        average_reward = np.mean(total_rewards)



        print(f"Test Results over {self.env.length_queue.maxlen} episodes:")
        print(f"Win Rate: {win_rate:.1%}")
        print(f"Average Reward: {average_reward:.3f}")
        print(f"Standard Deviation: {np.std(total_rewards):.3f}")


    def decay_epsilon(self):
        """Reduce exploration rate after each episode."""
        self.epsilon = max(self.final_epsilon, self.epsilon - self.epsilon_decay)


if __name__ == "__main__":
    env = gym.make("Blackjack-v1", natural=False, sab=False)
    env = gym.wrappers.RecordEpisodeStatistics(env, buffer_length=n_episodes)
    #inspect(env)

    agent = BlackjackAgent(env, learning_rate, start_epsilon, epsilon_decay, final_epsilon)
    agent.monte_carlo()


    env.close()
