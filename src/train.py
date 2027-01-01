"""Train SAC or TD3 on the standard Gymnasium BipedalWalker environment."""
import argparse
import csv
import json
import random
from dataclasses import asdict
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from .agents.sac import SACAgent, SACConfig
from .agents.td3 import TD3Agent, TD3Config

def make_agent(env, algorithm, smoke=False):
    if algorithm=="sac":
        cfg=SACConfig(batch_size=4,buffer_size=128,warmup_steps=4,update_after=4,hidden_dims=(32,32)) if smoke else SACConfig()
        return SACAgent(env,cfg)
    cfg=TD3Config(batch_size=4,buffer_size=128,start_steps=4,update_after=4,hidden_sizes=(32,32)) if smoke else TD3Config()
    return TD3Agent(env,cfg)

def run(args):
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    out=Path(args.out)
    out.mkdir(parents=True,exist_ok=False)
    env=gym.make("BipedalWalker-v3",hardcore=args.hardcore,max_episode_steps=args.max_steps)
    agent=make_agent(env,args.algorithm,args.smoke)
    env.action_space.seed(args.seed)
    rows=[]
    try:
        for i in range(args.episodes):
            obs,_=env.reset(seed=args.seed+i)
            total=0.0
            while True:
                if args.algorithm=="sac":
                    action=env.action_space.sample() if agent.total_steps<agent.cfg.warmup_steps else agent.act(obs)
                else:
                    action=agent.action(obs,training=True)
                next_obs,reward,terminated,truncated,_=env.step(action)
                # Keep the original training reward floor and scale. A time limit
                # ends an episode but does not imply an absorbing terminal state.
                agent.put(obs,action,max(-10.0,float(reward)),next_obs,terminated)
                agent.total_steps+=1
                if args.algorithm=="sac":
                    if agent.replay.size()>=agent.cfg.batch_size and agent.total_steps>=agent.cfg.update_after:
                        agent.update()
                else:
                    agent.update()
                total+=float(reward)
                obs=next_obs
                if terminated or truncated:
                    break
            rows.append(dict(episode=i+1,total_steps=agent.total_steps,updates=agent.update_steps,episode_return=total))
            print(rows[-1],flush=True)
    finally:
        env.close()
    with (out/"returns.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    torch.save(dict(actor=agent.actor.state_dict(),algorithm=args.algorithm,hardcore=args.hardcore,
                    config=asdict(agent.cfg),smoke=args.smoke),out/"actor.pt")
    (out/"config.json").write_text(json.dumps(vars(args),indent=2)+"\n")
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--algorithm",choices=["sac","td3"],default="sac")
    p.add_argument("--hardcore",action="store_true")
    p.add_argument("--episodes",type=int,default=None)
    p.add_argument("--max-steps",type=int,default=None)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--threads",type=int,default=1)
    p.add_argument("--smoke",action="store_true",help="Small model and replay buffer for quick functional validation.")
    p.add_argument("--out",default="runs/training")
    args=p.parse_args()
    if args.episodes is None: args.episodes=2 if args.smoke else (2000 if args.algorithm=="td3" else 1000)
    if args.max_steps is None: args.max_steps=12 if args.smoke else (2000 if args.hardcore else 1600)
    if min(args.episodes,args.max_steps,args.threads)<1: p.error("Positive episodes, max-steps and threads required")
    run(args)

if __name__=="__main__":
    main()
