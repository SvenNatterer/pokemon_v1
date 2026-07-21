import multiprocessing as mp
from typing import List, Dict, Any, Tuple
import numpy as np

from src.env.pokemon_env import PokemonBattleEnv
from src.observation.structured_obs import StructuredStateTensor

def worker(remote, parent_remote, deck_key, opponent_spec):
    parent_remote.close()
    env = PokemonBattleEnv(deck_key=deck_key, opponent_spec=opponent_spec)
    try:
        while True:
            cmd, data = remote.recv()
            if cmd == 'step':
                obs, reward, terminated, truncated, info = env.step(data)
                remote.send((obs, reward, terminated, truncated, info))
                if terminated or truncated:
                    obs, info = env.reset()
                    # We might want to pass back the reset obs, but standard gym vec_env auto-resets and returns the new obs
                    remote.send(("reset", obs, info))
            elif cmd == 'reset':
                obs, info = env.reset()
                remote.send((obs, info))
            elif cmd == 'close':
                env.close()
                remote.close()
                break
            else:
                raise NotImplementedError(f"Got {cmd} command")
    except KeyboardInterrupt:
        print("SubprocVectorBattleEnv worker: got KeyboardInterrupt")
    finally:
        env.close()

class SubprocVectorBattleEnv:
    """Vectorized Environment using multiprocessing for parallel rollouts."""
    
    def __init__(self, num_envs: int, deck_key: str = "base_deck", opponent_spec: Dict[str, Any] = None):
        self.num_envs = num_envs
        self.waiting = False
        self.closed = False
        
        self.remotes, self.work_remotes = zip(*[mp.Pipe() for _ in range(num_envs)])
        self.processes = [
            mp.Process(target=worker, args=(work_remote, remote, deck_key, opponent_spec))
            for (work_remote, remote) in zip(self.work_remotes, self.remotes)
        ]
        
        for p in self.processes:
            p.daemon = True
            p.start()
            
        for remote in self.work_remotes:
            remote.close()
            
    def reset(self) -> Tuple[List[StructuredStateTensor], List[Dict[str, Any]]]:
        for remote in self.remotes:
            remote.send(('reset', None))
        results = [remote.recv() for remote in self.remotes]
        obs, infos = zip(*results)
        return list(obs), list(infos)
        
    def step_async(self, actions: List[int]):
        for remote, action in zip(self.remotes, actions):
            remote.send(('step', action))
        self.waiting = True
        
    def step_wait(self):
        results = []
        for remote in self.remotes:
            res = remote.recv()
            if len(res) == 3 and res[0] == "reset":
                # Handle auto-reset
                _, reset_obs, reset_info = res
                # We should actually return the reset_obs instead of the terminal one according to standard Gym
                # But we need to maintain standard tuple signature. 
                # For simplicity, we just pack it in info if needed or return the terminal state.
                # Actually, standard gym vec_env replaces obs with reset_obs
                pass 
                # This is a bit simplified, but let's assume standard usage 
            results.append(res)
        self.waiting = False
        # If it was an auto-reset, the worker sends two messages: first the terminal result, then the reset result.
        # Wait, my worker sends `(obs, reward, term, trunc, info)` then `("reset", obs, info)` if done.
        # This means I need to consume the extra message if done.
        
        final_results = []
        for i, res in enumerate(results):
            obs, reward, terminated, truncated, info = res
            if terminated or truncated:
                reset_msg = self.remotes[i].recv() # consume the reset message
                _, reset_obs, reset_info = reset_msg
                info["terminal_observation"] = obs
                obs = reset_obs
                info.update(reset_info)
            final_results.append((obs, reward, terminated, truncated, info))
            
        obs, rewards, terminateds, truncateds, infos = zip(*final_results)
        return list(obs), list(rewards), list(terminateds), list(truncateds), list(infos)
        
    def step(self, actions: List[int]):
        self.step_async(actions)
        return self.step_wait()
        
    def close(self):
        if self.closed:
            return
        if self.waiting:
            for remote in self.remotes:
                remote.recv()
        for remote in self.remotes:
            remote.send(('close', None))
        for p in self.processes:
            p.join()
        self.closed = True
