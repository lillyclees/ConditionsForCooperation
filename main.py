import os
import datetime
from game import *

def make_dir(name):
    # log files set-up
    run = datetime.datetime.now()
    run = run.strftime(f"{name} %m:%d:%Y, %H:%M:%S")
    dir_name = f"run {run}"
    os.mkdir(dir_name)
    new_dir = f"{dir_name}/episodes"
    os.mkdir(new_dir)
    return dir_name

# game parameters
N_sims = 100 # number of simulation runs / episodes
T = 500 # time steps / episode length

#N = 10 # number of agents / population size
#K = N # threashold for collective action

networks = {"ER": ["ER", 0.5], #(Er)dos–Renyi random network, probably of edge creation
            "WS": ["WS", 0.2, 0.5], #(W)atts–(S)trogatz small-world network, k neighbors per node, probability of edge re-wiring
            "S": ["S"], #(S)tar
            "MH": ["MH"], #(M)ulti-(h)ub scale-free network
            "HOM": ["HOM"], #(Hom)ophilous network 
            "F": ["F"]} #(F)ully connected 

net_type = networks["F"] 

alpha = 0.15 # belief learning rate
delta = 0.95 # discount factor

p_f, f = 100.0, 0.2 # pf: fairness benchmark, f: unfairness parameter [0,1] = 1 - (x/p_f)

alpha_p = 1.15
p_0, p_1 = (1.0 - f) * p_f, alpha_p * p_f # inital offer, increased offer 
#p_0, p_1 = 100, 50

V_0, V_1 = 0.0, 50.0 # continuation value, shouldnt these be proportional to p_0 / p_1?
#V_0, V_1 = 0.0, p_1


risk_av = False

pop_sizes = [10, 50, 100]

for pop in pop_sizes:
    dir_name = make_dir(str(pop) + " players")
    
    #agent_aggs = [K = 2/3 N, ...]
    agent_aggs = [int(2/3 * pop), pop, alpha, delta, p_f, f, p_0, p_1, V_0, V_1]
    run_sims(N_sims, 
                T, 
                net_type,
                pop,
                agent_aggs,
                dir_name)
