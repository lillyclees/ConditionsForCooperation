import matplotlib.pyplot as plt
import math
import os
import datetime
import numpy as np
from agent import *
import networkx as nx
import time




def plot_avg_over_episodes(data, dir, episodes, threash, top_bar):
    #plt.plot(top_bar)
    plt.plot(data, label="Rejections")
    plt.plot(threash, label="Threashold")
    plt.legend(loc='best')

    plt.fill_between(episodes, data, threash, where=(data > threash), color='C0', alpha=0.3)

    plt.xlabel('Steps')
    plt.ylabel(f'Average % of rejections over {episodes} Episodes')
    plt.savefig(f"{dir}/{episodes} episodes")
    plt.close()
    #plt.show()

def plot_single_episode(ep_data, dir, episode, threash, top_bar):
    #plt.plot(top_bar)
    plt.plot(ep_data, label="Rejections")
    plt.plot(threash, label="Threashold")
    plt.legend(loc='best')

    plt.fill_between(len(ep_data), ep_data, threash, where=(ep_data > threash), color='C0', alpha=0.3)

    plt.xlabel('step t')
    plt.ylabel('"%" of players rejecting at t')
    plt.savefig(f"{dir}/episodes/episode {episode}")
    plt.close()
    #plt.show()


def save_game_info(N_sims, T, N, dir, agent_aggs, threash_met, avg_ttm, n_type, run_time):
    with open(f'{dir}/run info.txt', 'w') as file:
        info = [
                f"===SIMULATION RESULTS===",
                f"Threashold met: {(threash_met / N_sims) * 100}% ({threash_met} / {N_sims} games) || Avg time to meet threashold: {avg_ttm}",
                f"Run time: {run_time} mins",
                f"\n",
                f"===SIMULATION PARAMETERS===",
                f"Number of episodes: {N_sims}",
                f"Rounds per episode: {T}",
                f"Population size: {N}",
                f"Threashold: {agent_aggs[0]}",
                f"\n",
                f"=========================================",
                f"Alpha: {agent_aggs[2]} (belief learning rate)",
                f"Delta: {agent_aggs[3]} (discount factor)",
                f"p_f: {agent_aggs[4]} (fairness benchmark)",
                f"f: {agent_aggs[5]} (unfairness parameter)",
                f"p_0: {agent_aggs[6]} (inital offer)",
                f"p_1: {agent_aggs[7]} (increased offer)",
                f"V_0, V_1: {agent_aggs[8], agent_aggs[9]} (continuation value)"]
        
        file.writelines(line + "\n" for line in info)

        if n_type == "S":
            file.write('Star network\n')
        else:
            file.write('Fully connected network\n')

def build_graph(agents, N, pop_size):
    if N[0] == "ER":
        # Erdos–Renyi random network
        agents = nx.erdos_renyi_graph(agents, p=N[1])

    elif N[0] == "WS":
        # Watts–Strogatz small-world network
        agents = nx.watts_strogatz_graph(agents, k= int(N[1] * pop_size), p=N[2])

    elif N[0] == "S":
        # Centralised single-hub network
        agents = nx.star_graph(agents)

    elif N[0] == "MH":
        # Multi-hub scale-free network
        pass

    elif N[0] == "HOM":
        # Homophilous network (partitioned by ci or ri)
        pass

    else:
        # Fully connected network 
        agents = nx.complete_graph(agents)

    return agents

def run_sims(N_sims, T, n_type, N, agent_aggs, dir):
        start = time.time()
        threash = [(agent_aggs[0]/N)*100 for i in range(T)]
        data = [0 for i in range(T)]
        top_bar = [100 for i in range(T)]

        threash_met = 0
        time_to_meet = 0
        avg_ttm = "N/A"

        # running each episode and plotting episode outcome
        for episode in range(N_sims):
            agents = build_agents(*agent_aggs)

            agents = build_graph(agents, n_type, N)
            
            # creating belief state about each neighbor
            for agent in agents.nodes():
                agent.create_neighors(list(agents.neighbors(agent)))

            episode_data = run_simulation(T, agents, *agent_aggs)
            scaled_rejections = [(i/N)*100 for i in episode_data[1]] # scaling rejections as % of pop_size

            if episode_data[3] == True:
                threash_met += 1
                time_to_meet += episode_data[4]
                if threash_met < 5:
                    plot_single_episode(scaled_rejections, dir, episode, threash, top_bar)
            
            data = [data[i] + scaled_rejections[i] for i in range(T)]


        # plot average % of rejections over all episodes
        data = [i/N_sims for i in data]
        plot_avg_over_episodes(data, dir, N_sims, threash, top_bar)

        end = time.time()
        run_time = (end-start) / 60
        
        if threash_met > 0:
            avg_ttm = (time_to_meet + 1) / threash_met

        save_game_info(N_sims, T, N, dir, agent_aggs, threash_met, avg_ttm, n_type, run_time)


def run_simulation(T, G, K, N, alpha, delta, p_f, f, p_0, p_1, V_0, V_1):
    history = [[],[],[], False, 0] # [p(rejecting), rejections, acceptences, threashold met, time threashold met]
    current_p = p_0

    agents = list(G.nodes)
    for step in range(T):
        threash_met = False
        rejections = 0

        # each agent moves
        for agent in agents:
            if agent.move(current_p, p_1, delta, V_1, V_0) == 0:
                rejections += 1

        # checking if threashold was met, if so, updating reward 
        if rejections >= K and threash_met == False:
            history[3] = True
            history[4] = step
            current_p = p_1
        
        # updating each agent's belief 
        for agent in agents:
            # getting information about agent's neighbor's actions
            neighbors = []
            for peer in list(G.neighbors(agent)):
                # peer rejected/accepted = [1, 0]/[0, 1]
                neighbors.append([1 - peer.last_choice, peer.last_choice])

            # updating agent's belief 
            agent.update_belief(neighbors)

        history[0].append(rejections/N)
        history[1].append(rejections)
        history[2].append(N - rejections)

    return history


def build_agents(K, N, alpha, delta, p_f, f, p_0, p_1, V_0, V_1):
    agents = []

    rho = np.random.uniform(0.01, 0.10, size=N) # p: risk aversion coefficient
    beta = np.random.uniform(1.0, 5.0, size=N) # b: choice sensitivity
    #C = np.random.uniform(p_0, p_0, size=N)
    C = np.random.uniform(0.5*p_0, 5.0, size=N) # C: oppertunity cost

    r = np.random.normal(loc=p_f, scale=5.0, size=N) # r: reservation threashold, minimum amount of compensation / maximum cost 
    fairness_part = 1 # [0,1] percentage of agents who participated in generating the fairness criteria

    for i in range(N):
        included = True if random.uniform(0, 1) < fairness_part else False
        player = Agent(K, N, rho[i], beta[i], C[i], r[i], alpha, included)
        agents.append(player)

    return agents
