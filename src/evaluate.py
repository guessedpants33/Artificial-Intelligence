"""Evaluate a saved actor without training or exploration noise."""
import argparse
from pathlib import Path
import gymnasium as gym
import numpy as np
import torch
from .agents.sac import GaussianPolicy
from .agents.td3 import DeterministicActor

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint",type=Path);p.add_argument("--episodes",type=int,default=5)
    p.add_argument("--max-steps",type=int,default=1600);p.add_argument("--seed",type=int,default=100)
    args=p.parse_args()
    if min(args.episodes,args.max_steps)<1: p.error("Positive episode and step counts required")
    torch.set_num_threads(1)
    ckpt=torch.load(args.checkpoint,map_location="cpu",weights_only=True)
    env=gym.make("BipedalWalker-v3",hardcore=ckpt["hardcore"],max_episode_steps=args.max_steps)
    obs_dim=int(np.prod(env.observation_space.shape));act_dim=int(np.prod(env.action_space.shape))
    lo,hi=env.action_space.low,env.action_space.high
    if ckpt["algorithm"]=="sac":
        actor=GaussianPolicy(obs_dim,act_dim,lo,hi,ckpt["config"]["hidden_dims"])
    else:
        actor=DeterministicActor(obs_dim,act_dim,ckpt["config"]["hidden_sizes"],lo,hi)
    actor.load_state_dict(ckpt["actor"]);actor.eval()
    totals=[]
    try:
        for i in range(args.episodes):
            obs,_=env.reset(seed=args.seed+i);total=0
            while True:
                with torch.no_grad():
                    x=torch.tensor(obs,dtype=torch.float32).unsqueeze(0)
                    action=actor.sample(x)[2] if ckpt["algorithm"]=="sac" else actor(x)
                obs,r,term,trunc,_=env.step(action.squeeze(0).numpy())
                total+=r
                if term or trunc: break
            totals.append(total)
    finally:
        env.close()
    print(f"Returns: {totals}; mean: {np.mean(totals):.3f} (smoke checkpoint={ckpt['smoke']})")

if __name__=="__main__":
    main()
