"""Matched-budget HERD/Alg.4 pilots on real EvoGym trajectories."""
from __future__ import annotations

import csv
from dataclasses import asdict
from datetime import datetime
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
import time
from zoneinfo import ZoneInfo

import numpy as np
import torch

from .design import RobotHierarchy, CEM, Design, decode_flat, valid_body, expmap0
from .envs import MorphologyEnv
from .policy import (ActorCritic, Normalizer, stack_observations, to_torch,
                     generalized_advantage, ppo_update)
from .vector import SimulatorPool

BASE = Path(__file__).resolve().parents[1]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+"\n")
    temp.replace(path)


def now():
    return datetime.now(ZoneInfo("America/Phoenix")).isoformat()


def save_checkpoint(path, state):
    path = Path(path)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def evaluate_design(model, normalizer, task, design, device, episodes=1, seed=0):
    if not valid_body(design.body):
        return {"valid": False, "returns": [], "mean_return": None, "steps": 0,
                "reason": "CEM-mean argmax design is disconnected or has no actuator"}
    env = MorphologyEnv(task, design.body, design.groups)
    records = []
    model.eval()
    try:
        for episode in range(episodes):
            raw, _ = env.reset(seed=seed+episode)
            total = 0.
            limit = env.raw_env.spec.max_episode_steps
            for step in range(1, limit+1):
                observation = normalizer.observations(stack_observations([raw]), update=False)
                with torch.no_grad():
                    action = model.deterministic_actions(to_torch(observation, device))
                raw, reward, terminated, truncated, info = env.step(action[0].cpu().numpy())
                total += reward
                if terminated or truncated:
                    break
            records.append({"episode": episode, "return": float(total), "steps": step,
                            "terminated": terminated, "truncated": truncated,
                            "x_start_m": info["x_start_m"], "x_end_m": info["x_end_m"],
                            "displacement_m": info["displacement_m"],
                            "goal_reached": bool(terminated and info["x_end_m"]>7.9)})
    finally:
        env.close()
    returns = [record["return"] for record in records]
    return {"valid": True, "returns": returns, "mean_return": float(np.mean(returns)),
            "std_return": float(np.std(returns)), "steps": sum(r["steps"] for r in records),
            "episodes": records}


def checkpoint(model, optimizer, normalizer, design, config, cem, iteration, score):
    return {"format": 1, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "normalizer": normalizer.state(), "global_dim": model.global_dim,
            "action_std": model.action_std, "body": design.body.copy(),
            "groups": design.groups.copy(), "node_id": design.node_id, "level": design.level,
            "config": config, "iteration": iteration, "validation_score": score,
            "cem_mean": cem.mean.copy(), "cem_iteration": cem.iteration,
            "cem_rng": cem.rng.bit_generator.state,
            "torch_rng": torch.get_rng_state(), "numpy_rng": np.random.get_state()}


def load_checkpoint(path, device):
    state = torch.load(path, map_location=device, weights_only=False)
    model = ActorCritic(state["global_dim"], state["action_std"]).to(device)
    model.load_state_dict(state["model"])
    normalizer = Normalizer(state["global_dim"])
    normalizer.load(state["normalizer"])
    design = Design(state["body"], state["groups"], state["node_id"], state["level"])
    return state, model, normalizer, design


def collect(model, normalizer, workers, design, horizon, device, seed):
    raw = workers.design(design, seed)
    normalized = normalizer.observations(raw, update=True)
    normalizer.reset_returns(workers.n_envs)
    observations, actions, logs, values, rewards, dones = [], [], [], [], [], []
    discounted_raw = np.zeros(workers.n_envs)
    raw_total = np.zeros(workers.n_envs)
    discount = np.ones(workers.n_envs)
    complete_returns = []
    model.eval()
    for step in range(horizon):
        observation = to_torch(normalized, device)
        with torch.no_grad():
            value, action, log_probability, _ = model(observation)
        next_raw, raw_reward, terminated, truncated, infos = workers.step(action.cpu().numpy())
        done = terminated | truncated
        normalized_reward = normalizer.rewards(raw_reward, done)
        # TimeLimit truncation bootstraps from its terminal observation, never
        # the reset episode or a subsequently installed morphology.
        if np.any(truncated):
            terminal_normalized = normalizer.observations(next_raw, update=False)
            with torch.no_grad():
                terminal_value = model.value(to_torch(terminal_normalized, device)).cpu().numpy()
            normalized_reward[truncated] += .99 * terminal_value[truncated]
        observations.append(observation)
        actions.append(action)
        logs.append(log_probability)
        values.append(value)
        rewards.append(torch.as_tensor(normalized_reward, device=device))
        dones.append(torch.as_tensor(done, device=device))
        discounted_raw += discount * raw_reward
        discount *= .99
        raw_total += raw_reward
        for info in infos:
            if "raw_return" in info:
                complete_returns.append(info["raw_return"])
        next_raw = workers.reset_finished(next_raw, done, seed+step*workers.n_envs+1000)
        discount[done] = 1.
        normalized = normalizer.observations(next_raw, update=True)
    with torch.no_grad():
        final_value = model.value(to_torch(normalized, device))
    value = torch.stack(values)
    next_values = torch.cat((value[1:], final_value[None]), dim=0)
    advantage, returns = generalized_advantage(torch.stack(rewards), value, next_values, torch.stack(dones))
    flatten = lambda tensor: tensor.flatten(0, 1)
    batch = {"observation": {key: flatten(torch.stack([o[key] for o in observations])) for key in observations[0]},
             "actions": flatten(torch.stack(actions)), "old_log_probability": flatten(torch.stack(logs)),
             "old_value": flatten(value), "advantage": flatten(advantage), "returns": flatten(returns)}
    return batch, float(discounted_raw.mean()), {"raw_rollout_return": float(raw_total.mean()),
                                                "completed_episode_returns": complete_returns}


def concatenate_batches(batches):
    result = {key: torch.cat([batch[key] for batch in batches]) for key in batches[0] if key!="observation"}
    result["observation"] = {key: torch.cat([b["observation"][key] for b in batches]) for key in batches[0]["observation"]}
    return result


def run_method(args, method, run_dir, hierarchy, device):
    started = time.monotonic()
    run_dir.mkdir(parents=True, exist_ok=False)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.startswith("cuda"):
        torch.cuda.manual_seed_all(args.seed)
        torch.cuda.reset_peak_memory_stats(device)
    torch.set_num_threads(1)
    global_dim = 14
    model = ActorCritic(global_dim).to(device)
    normalizer = Normalizer(global_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=2.5e-4, eps=1e-5)
    cem = CEM(2 if method=="herd" else 125, population=args.population,
              total_iterations=args.iterations, seed=args.seed,
              sigma_start=.2, sigma_end=.01, elite_fraction=.5)
    config = {**vars(args), "output": str(args.output), "config": str(args.config) if args.config else None,
              "method": method, "task": args.task, "device": device, "started_at": now(),
              "global_dim": global_dim, "initial_policy_sha256": model.fingerprint(),
              "ppo": {"learning_rate":2.5e-4,"linear_decay":True,"gamma":.99,"gae_lambda":.95,
                      "clip":.1,"value_coefficient":.5,"entropy_coefficient":.01,
                      "epochs":args.epochs,"minibatches":args.minibatches,"action_std_fixed":.2,
                      "observation_normalization":True,"reward_normalization":True,"clip_norm":10},
              "training_budget": args.iterations*args.population*args.workers*args.rollout_steps,
              "cem_sigma_is": "standard_deviation, source sampler convention",
              "fitness": "mean discounted raw rollout return across workers; per-episode discount restarts",
              "hierarchy": hierarchy.metadata if hierarchy is not None else None,
              "versions": {p:importlib.metadata.version(p) for p in ("torch","numpy","evogym","gymnasium")},
              "python":platform.python_version(),"cpu_count":os.cpu_count(),
              "gpu_name":torch.cuda.get_device_name(torch.device(device)) if device.startswith("cuda") else None,
              "status":"running"}
    write_json(run_dir/"config.json",config)
    workers = SimulatorPool(args.task, args.workers)
    best_score = -float("inf")
    training_steps = evaluation_steps = rejected = 0
    timing = {"collection":0.,"ppo":0.,"evaluation":0.}
    log_handle = (run_dir/"iterations.csv").open("w",newline="")
    event_handle = (run_dir/"evaluations.jsonl").open("w")
    writer = None
    try:
        for iteration in range(args.iterations):
            sigma = cem.sigma
            samples = cem.ask()
            designs = hierarchy.decode_many(samples) if method=="herd" else [decode_flat(v) for v in samples]
            rejected_iteration = 0
            for i, design in enumerate(designs):
                while not valid_body(design.body):
                    rejected_iteration += 1
                    if rejected_iteration>10000:
                        raise RuntimeError("Could not sample a valid flat design after 10000 rejections")
                    samples[i] = cem.ask()[0]
                    design = decode_flat(samples[i])
                designs[i] = design
            rejected += rejected_iteration
            batches, fitness, raw_rollout = [], [], []
            phase = time.monotonic()
            for rank, design in enumerate(designs):
                batch, score, rollout_info = collect(model, normalizer, workers, design,
                                                     args.rollout_steps, device,
                                                     args.seed+10000*iteration+100*rank)
                batches.append(batch)
                fitness.append(score)
                raw_rollout.append(rollout_info["raw_rollout_return"])
                training_steps += args.workers*args.rollout_steps
            timing["collection"] += time.monotonic()-phase
            joint = concatenate_batches(batches)
            phase = time.monotonic()
            for group in optimizer.param_groups:
                group["lr"] = 2.5e-4 * (1-iteration/args.iterations)
            losses = ppo_update(model,optimizer,**joint,epochs=args.epochs,minibatches=args.minibatches)
            timing["ppo"] += time.monotonic()-phase
            elites = cem.tell(samples,np.asarray(fitness))
            mean_design = hierarchy.decode(cem.mean) if method=="herd" else decode_flat(cem.mean)
            population_best = designs[int(np.argmax(fitness))]
            phase = time.monotonic()
            evaluations = {}
            for kind, design in (("cem_mean",mean_design),("best_population",population_best)):
                evaluation = evaluate_design(model,normalizer,args.task,design,device,seed=args.seed+100000)
                evaluation_steps += evaluation["steps"]
                evaluations[kind] = evaluation
                event_handle.write(json.dumps({"iteration":iteration,"kind":kind,**evaluation})+"\n")
                if evaluation["valid"] and evaluation["mean_return"]>best_score:
                    best_score = evaluation["mean_return"]
                    state=checkpoint(model,optimizer,normalizer,design,config,cem,iteration,best_score)
                    state["selection_kind"] = kind
                    save_checkpoint(run_dir/"best_model.pt",state)
                    np.savez_compressed(run_dir/"best_design.npz",body=design.body,groups=design.groups)
            timing["evaluation"] += time.monotonic()-phase
            save_checkpoint(run_dir/"final_model.pt",checkpoint(model,optimizer,normalizer,mean_design,config,cem,iteration,
                                  evaluations["cem_mean"]["mean_return"]))
            np.savez_compressed(run_dir/f"population_{iteration:03d}.npz",samples=samples,
                                 fitness=fitness,bodies=np.stack([d.body for d in designs]),
                                 groups=np.stack([d.groups for d in designs]),elites=elites,
                                 mean=cem.mean,mean_body=mean_design.body,mean_groups=mean_design.groups)
            row={"iteration":iteration,"training_steps":training_steps,"evaluation_steps":evaluation_steps,
                 "wall_seconds":time.monotonic()-started,"sigma_std":sigma,
                 "cem_mean_norm_tangent":float(np.linalg.norm(cem.mean)),
                 "cem_mean_norm_disk":float(np.linalg.norm(expmap0(cem.mean))) if method=="herd" else None,
                 "cem_mean_valid":valid_body(mean_design.body),
                 "mean_design_return":evaluations["cem_mean"]["mean_return"],
                 "best_population_return":evaluations["best_population"]["mean_return"],
                 "best_observed_return":best_score,"fitness_mean":float(np.mean(fitness)),
                 "raw_rollout_return_mean":float(np.mean(raw_rollout)),
                 "rejected_proposals":rejected_iteration,
                 "sampled_group_count_mean":float(np.mean([d.stats()["group_count"] for d in designs])),
                 **mean_design.stats(),**losses}
            if writer is None:
                writer=csv.DictWriter(log_handle,fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row);log_handle.flush();event_handle.flush()
            print(f"[{method}] iteration {iteration+1}/{args.iterations}; steps={training_steps}; "
                  f"mean return={row['mean_design_return']}; best={best_score:.5f}; "
                  f"groups={row['group_count']}; elapsed={row['wall_seconds']:.1f}s",flush=True)
            del joint,batches
        phase=time.monotonic()
        state,best_model,best_normalizer,best_design=load_checkpoint(run_dir/"best_model.pt",device)
        final_best=evaluate_design(best_model,best_normalizer,args.task,best_design,device,
                                   episodes=args.final_eval_episodes,seed=args.seed+200000)
        evaluation_steps+=final_best["steps"]
        timing["evaluation"]+=time.monotonic()-phase
        elapsed=time.monotonic()-started
        summary={"task":args.task,"method":method,"seed":args.seed,"device":device,
                 "training_steps":training_steps,"evaluation_steps":evaluation_steps,
                 "wall_seconds":elapsed,"timing_seconds":timing,"rejected_proposals":rejected,
                 "initial_policy_sha256":config["initial_policy_sha256"],
                 "best_observed_return":best_score,"best_selection_kind":state["selection_kind"],
                 "best_design_stats":best_design.stats(),"best_checkpoint_evaluation":final_best,
                 "final_mean_evaluation":evaluations["cem_mean"],
                 "cuda_peak_allocated_bytes":torch.cuda.max_memory_allocated(device) if device.startswith("cuda") else 0,
                 "note":"Single training seed; repeated deterministic episodes are not independent training seeds."}
        assert training_steps==config["training_budget"]
        write_json(run_dir/"summary.json",summary)
        config.update(status="complete",finished_at=now(),training_steps_actual=training_steps)
        write_json(run_dir/"config.json",config)
        return summary
    finally:
        log_handle.close();event_handle.close();workers.close()
