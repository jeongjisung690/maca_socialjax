#!/usr/bin/env python3
"""Roll out a trained policy checkpoint and log per-step behaviour for inspection.

Loads one ``.pkl`` policy (the Actor params that the MAPPO / MACA / MHMAE / IPPO
training scripts save into ``checkpoints/``), runs it for ``--steps`` steps in
the environment, and writes:

  <out>/steps.csv     one row per (step, agent): action, reward, position,
                      orientation, frozen flag, apples on map (+ dirt count in
                      clean_up)
  <out>/summary.json  per-agent totals (apples eaten, zaps fired, steps spent
                      frozen, clean beams in clean_up, action histogram), team
                      total, mean/minimum individual return, Jain's index, Gini
                      coefficient, and coarse apple / dirt count traces
  <out>/frames/*.png  (only with --frames) rendered RGB frame per step
  <out>/rollout.gif   (only with --gif)

Supported ``--env`` values are the keys of ``evaluate_models.TASKS``
(clean_up, harvest_common_open, harvest_partnership, gift, territory_open).
Action names and item ids are read from the env module's ``Actions`` /
``Items`` enums, so any grid env with the standard render loop works.

The network architecture (small MAPPO/MACA/MHMAE Actor vs. the larger IPPO
ActorCritic) is auto-detected from the pickled parameter tree, reusing the
helpers in ``evaluate_models.py``.

FCGrad resumable checkpoints (initial/latest/final.pkl) are also supported.
Their saved environment settings and activation are reused automatically.
For *_actor.pkl, a sibling config.yaml is used if present; --config can select
the saved training config explicitly. CLI overrides take precedence.

Returns use unshared ``info["original_rewards"]`` summed over all requested
steps without discounting. Team return is the sum of these individual returns.
Jain's index = sum(R)^2 / (N * sum(R^2)); Gini = sum_ij |Ri-Rj| / (2*N*sum(R)).
For all-zero returns or any negative return, Jain/Gini are reported as N/A
(JSON null), since the nonnegative fairness interpretation is undefined.
The CSV ``reward`` and summary ``return_train_signal`` retain the evaluation
environment's shared signal; they need not match the training reward mode.

Examples
--------
    python algorithms/visualize_rollout.py --env clean_up \
        --ckpt checkpoints/periodic/clean_up_seed30_reward_MACA_JNT_step50000000.pkl

    python algorithms/visualize_rollout.py --env harvest_common_open \
        --ckpt checkpoints/periodic/harvest_common_open_seed30_reward_MACA_JNT_step50000000.pkl \
        --gif

    python algorithms/visualize_rollout.py --env clean_up \
        --ckpt checkpoints/mhmae/cleanup/clean_up_seed30_mhmae_ratio0.5_step100000000.pkl \
        --steps 1000 --seed 3 --greedy --frames --gif
"""

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import jax
import jax.numpy as jnp

import socialjax
from evaluate_models import TASKS, select_network, load_policy_checkpoint


def resolve_rollout_settings(task_name, config, num_agents=None,
                             num_inner_steps=None, activation=None, observation_version=None):
    """Merge task defaults, saved training settings, then explicit overrides."""
    task = TASKS[task_name]
    if config.get("ENV_NAME", task["env_name"]) != task["env_name"]:
        raise ValueError(
            f"--env {task_name} does not match saved ENV_NAME={config['ENV_NAME']}")
    env_kwargs = dict(num_agents=task["num_agents"], num_inner_steps=1000)
    env_kwargs.update(task.get("env_kwargs", {}))
    env_kwargs.update(config.get("ENV_KWARGS", {}))
    if task_name == "clean_up":
        env_kwargs.setdefault("observation_version", "legacy")
        if observation_version is not None:
            env_kwargs["observation_version"] = observation_version
    if num_agents is not None:
        env_kwargs["num_agents"] = num_agents
    if num_inner_steps is not None:
        env_kwargs["num_inner_steps"] = num_inner_steps
    # Shared mode exposes unshared original_rewards without individual-mode scaling.
    env_kwargs.update(shared_rewards=True, cnn=True, jit=True)
    return env_kwargs, activation or config.get("ACTIVATION", "relu")


def env_enums(env):
    """Return the ``Actions`` and ``Items`` IntEnums of the env's own module."""
    mod = sys.modules[type(env).__module__]
    return getattr(mod, "Actions", None), getattr(mod, "Items", None)


def action_names(env):
    n = env.action_space().n
    actions, _ = env_enums(env)
    if actions is not None and len(actions) == n:
        return [a.name for a in actions]
    return [f"a{i}" for i in range(n)]


def return_metrics(individual_returns):
    """Summarize cumulative individual returns, never shared reward signals.

    Jain/Gini require nonnegative returns with a positive total here. Undefined
    values are None so summary.json stays valid JSON, including zero-reward runs.
    """
    returns = np.asarray(individual_returns, dtype=np.float64)
    if returns.ndim != 1 or returns.size == 0 or not np.isfinite(returns).all():
        raise ValueError("Expected a nonempty, finite vector of individual returns")
    total = returns.sum()
    jain = gini = None
    if total > 0 and np.all(returns >= 0):
        # Scaling avoids overflow/underflow without changing either index.
        scaled = returns / returns.max()
        jain = float(scaled.sum() ** 2 / (returns.size * np.sum(scaled ** 2)))
        gini = float(np.abs(scaled[:, None] - scaled[None, :]).sum()
                     / (2 * returns.size * scaled.sum()))
    return {
        "team_return_original": float(total),
        "mean_return_original": float(returns.mean()),
        "min_return_original": float(returns.min()),
        "jains_index": jain,
        "gini_coefficient": gini,
    }


def build_rollout(env, net, net_name, num_steps, greedy):
    """JIT-compiled scan over the episode; returns stacked per-step logs + states."""
    obs_shape = env.observation_space()[0].shape

    def apply_pi(params, obs_batch):
        out = net.apply(params, obs_batch)
        return out[0] if net_name == "ActorCritic" else out

    @jax.jit
    def rollout(params, rng):
        rng, rk = jax.random.split(rng)
        obs, state0 = env.reset(rk)

        def step(carry, _):
            rng, obs, state = carry
            obs_batch = obs.reshape(-1, *obs_shape)
            pi = apply_pi(params, obs_batch)
            rng, ak = jax.random.split(rng)
            actions = pi.mode() if greedy else pi.sample(seed=ak)
            rng, sk = jax.random.split(rng)
            obs_n, state_n, reward, done, info = env.step(sk, state, actions)
            log = {
                "action": actions,
                "action_prob": jnp.take_along_axis(
                    pi.probs, actions[:, None], axis=1).squeeze(-1),
                "reward": jnp.asarray(reward, dtype=jnp.float32).reshape(env.num_agents),
                "original_reward": jnp.asarray(
                    info["original_rewards"], dtype=jnp.float32).reshape(env.num_agents),
                "done": jnp.asarray(done["__all__"]),
            }
            return (rng, obs_n, state_n), (log, state_n)

        (_, _, _), (logs, states) = jax.lax.scan(
            step, (rng, obs, state0), None, num_steps)
        return state0, logs, states

    return rollout


def fast_render(env, state, tile_size=32):
    """numpy re-implementation of ``env.render`` (same output image).

    The env's own ``render`` compares every grid cell against a JAX array of
    agent ids, which costs ~45 s per frame; this version does the same work with
    numpy and the env's cached ``render_tile`` in well under a second.
    """
    grid = np.asarray(state.grid)
    locs = np.asarray(state.agent_locs)
    pad = env.PADDING
    wall = 1  # Items.wall == 1 in every socialjax env
    grid = np.pad(grid, ((pad, pad), (pad, pad)), constant_values=wall)
    agent_ids = np.asarray(env._agents)           # grid value of agent i

    highlight = np.zeros(grid.shape, dtype=bool)
    for a in range(env.num_agents):
        sx, sy = env.get_obs_point(locs[a])
        sx, sy = int(sx), int(sy)
        highlight[sx:sx + env.OBS_SIZE, sy:sy + env.OBS_SIZE] = True

    # map grid value -> agent direction (only where an agent stands)
    dir_of = {int(agent_ids[a]): int(locs[a, 2]) for a in range(env.num_agents)}

    H, W = grid.shape
    img = np.zeros((H * tile_size, W * tile_size, 3), dtype=np.uint8)
    for i in range(H):
        for j in range(W):
            cell = int(grid[i, j])
            tile = env.render_tile(
                cell if cell != 0 else None,
                agent_dir=dir_of.get(cell),
                agent_hat=False,
                highlight=bool(highlight[i, j]),
                tile_size=tile_size,
            )
            img[i * tile_size:(i + 1) * tile_size, j * tile_size:(j + 1) * tile_size] = tile
    crop = (pad - 1) * tile_size
    return np.rot90(img[crop:-crop, crop:-crop], 2)


def extract_state_fields(env, states, t):
    """Pull human-readable scalars out of the (stacked) State at index t.

    Works for every grid env (clean_up, harvest_common_open, ...): agent
    position / orientation / frozen flag always, apple count whenever the env's
    ``Items`` enum has an ``apple``, dirt count whenever it has ``dirt``.
    """
    s = jax.tree_util.tree_map(lambda x: np.asarray(x[t]), states)
    _, items = env_enums(env)
    out = {}
    locs = np.asarray(s.agent_locs)          # [N, 3] = (row, col, dir)
    out["row"] = locs[:, 0]
    out["col"] = locs[:, 1]
    out["dir"] = locs[:, 2]
    if hasattr(s, "freeze"):
        fr = np.asarray(s.freeze)
        out["frozen"] = (fr > 0).astype(int) if fr.ndim == 1 else (fr > 0).any(-1).astype(int)
    if items is not None and hasattr(items, "apple"):
        out["apple_count"] = int(np.sum(np.asarray(s.grid) == items.apple))
    if items is not None and hasattr(items, "dirt") and hasattr(s, "potential_dirt_and_dirt_label"):
        out["dirt_count"] = int(np.sum(np.asarray(s.potential_dirt_and_dirt_label) == items.dirt))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env", required=True, choices=list(TASKS))
    ap.add_argument("--ckpt", required=True,
                    help="path to policy params or an FCGrad resumable .pkl checkpoint")
    ap.add_argument("--config", default=None,
                    help="saved training config.yaml (overrides embedded config; "
                         "auto-loaded beside *_actor.pkl if available)")
    ap.add_argument("--activation", choices=("relu", "tanh"), default=None,
                    help="network activation (default: saved config, otherwise relu)")
    ap.add_argument("--observation-version", choices=("corrected", "legacy"), default=None,
                    help="Cleanup observation version; default saved config, otherwise legacy")
    ap.add_argument("--steps", type=int, default=1000,
                    help="number of env steps to roll out (default 1000)")
    ap.add_argument("--num-agents", type=int, default=None)
    ap.add_argument("--num-inner-steps", type=int, default=None,
                    help="episode length (default: saved config, otherwise 1000)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--greedy", action="store_true", help="argmax actions")
    ap.add_argument("--out", default=None,
                    help="output dir (default evaluation/rollouts/<env>/<ckpt stem>)")
    ap.add_argument("--frames", action="store_true", help="save per-step PNG frames")
    ap.add_argument("--gif", action="store_true", help="save rollout.gif")
    ap.add_argument("--gif-duration", type=int, default=100, help="ms per frame")
    ap.add_argument("--print-every", type=int, default=0,
                    help="print per-step actions/rewards every k steps (0 = off)")
    args = ap.parse_args()
    if args.steps <= 0:
        ap.error("--steps must be positive")

    params, config = load_policy_checkpoint(args.ckpt)
    config_path = Path(args.config) if args.config else None
    if config_path is None and not config and Path(args.ckpt).stem.endswith("_actor"):
        sibling = Path(args.ckpt).with_name("config.yaml")
        if sibling.is_file():
            config_path = sibling
    if config_path is not None:
        from omegaconf import OmegaConf
        config = OmegaConf.to_container(OmegaConf.load(config_path), resolve=True)
    env_kwargs, activation = resolve_rollout_settings(
        args.env, config, args.num_agents, args.num_inner_steps, args.activation,
        args.observation_version)
    num_agents = env_kwargs["num_agents"]
    env = socialjax.make(TASKS[args.env]["env_name"], **env_kwargs)
    names = action_names(env)

    net_name, net = select_network(params, env, activation)
    print(f"checkpoint : {args.ckpt}")
    print(f"network    : {net_name}   agents={num_agents}   steps={args.steps}   "
          f"seed={args.seed}   greedy={args.greedy}")

    out_dir = Path(args.out) if args.out else (
        Path("evaluation/rollouts") / args.env / Path(args.ckpt).stem)
    out_dir.mkdir(parents=True, exist_ok=True)

    rollout = build_rollout(env, net, net_name, args.steps, args.greedy)
    state0, logs, states = rollout(params, jax.random.PRNGKey(args.seed))
    logs = jax.tree_util.tree_map(np.asarray, logs)

    # ------------------------------------------------------------------ CSV
    T, N = logs["action"].shape
    csv_path = out_dir / "steps.csv"
    fields = ["step", "agent", "action", "action_name", "action_prob", "reward",
              "original_reward", "row", "col", "dir", "frozen",
              "dirt_count", "apple_count"]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for t in range(T):
            sf = extract_state_fields(env, states, t)
            for i in range(N):
                a = int(logs["action"][t, i])
                w.writerow({
                    "step": t, "agent": i, "action": a, "action_name": names[a],
                    "action_prob": float(logs["action_prob"][t, i]),
                    "reward": float(logs["reward"][t, i]),
                    "original_reward": float(logs["original_reward"][t, i]),
                    "row": int(sf["row"][i]), "col": int(sf["col"][i]),
                    "dir": int(sf["dir"][i]),
                    "frozen": int(sf["frozen"][i]) if "frozen" in sf else "",
                    "dirt_count": sf.get("dirt_count", ""),
                    "apple_count": sf.get("apple_count", ""),
                })
            if args.print_every and t % args.print_every == 0:
                acts = ", ".join(names[int(a)] for a in logs["action"][t])
                print(f"[t={t:4d}] r={logs['original_reward'][t].tolist()} "
                      f"dirt={sf.get('dirt_count', '-')} apples={sf.get('apple_count', '-')} | {acts}")

    # -------------------------------------------------------------- summary
    hist = np.stack([np.bincount(logs["action"][:, i], minlength=len(names))
                     for i in range(N)])            # [N, A]
    frozen_all = None
    if "frozen" in sf:  # [T, N] 1 where the agent was zapped / frozen that step
        frozen_all = np.stack([extract_state_fields(env, states, t)["frozen"] for t in range(T)])
    per_agent = []
    individual_returns = logs["original_reward"].sum(axis=0, dtype=np.float64)
    for i in range(N):
        d = {
            "agent": i,
            "return_original": float(individual_returns[i]),
            "return_train_signal": float(logs["reward"][:, i].sum()),
            "action_hist": {names[a]: int(hist[i, a]) for a in range(len(names))},
        }
        # Only apple scenarios can interpret return as the number of apples eaten.
        if args.env in ("clean_up", "harvest_common_open", "harvest_partnership"):
            d["apples_eaten"] = float(individual_returns[i])
        if "zap_forward" in names:
            d["zaps"] = int(hist[i, names.index("zap_forward")])
        if "zap_clean" in names:
            d["clean_beams"] = int(hist[i, names.index("zap_clean")])
        if frozen_all is not None:
            d["steps_frozen"] = int(frozen_all[:, i].sum())
        per_agent.append(d)
    summary = {
        "checkpoint": args.ckpt, "network": net_name, "env": args.env,
        "steps": T, "num_agents": N, "seed": args.seed, "greedy": args.greedy,
        **return_metrics(individual_returns),
        "per_agent": per_agent,
    }
    # coarse (~50 point) traces of map-level counts: apples on map, dirt in river
    trace_ts = list(range(0, T, max(1, T // 50)))
    for key in ("apple_count", "dirt_count"):
        if key in sf:
            summary[f"{key}_trace"] = [
                extract_state_fields(env, states, t)[key] for t in trace_ts]
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, allow_nan=False)

    # ---------------------------------------------------------------- print
    print(f"\nteam return (original rewards): {summary['team_return_original']:.1f}")
    print(f"mean return (original rewards): {summary['mean_return_original']:.3f}")
    print(f"min return  (original rewards): {summary['min_return_original']:.3f}")
    for label, key in (("Jain's index", "jains_index"), ("Gini coefficient", "gini_coefficient")):
        value = summary[key]
        print(f"{label}: {value:.4f}" if value is not None else f"{label}: N/A")
    hdr = f"{'agent':>5} {'return':>7} " + " ".join(f"{n[:9]:>9}" for n in names)
    print(hdr)
    for d in per_agent:
        print(f"{d['agent']:>5} {d['return_original']:>7.1f} "
              + " ".join(f"{d['action_hist'][n]:>9d}" for n in names))
    print(f"\nwrote {csv_path}\nwrote {out_dir / 'summary.json'}")

    # --------------------------------------------------------------- frames
    if args.frames or args.gif:
        from PIL import Image
        print(f"rendering {T + 1} frames ...")
        imgs = [fast_render(env, jax.tree_util.tree_map(np.asarray, state0))]
        for t in range(T):
            imgs.append(fast_render(env, jax.tree_util.tree_map(lambda x: np.asarray(x[t]), states)))
            if (t + 1) % 100 == 0:
                print(f"  {t + 1}/{T}")
        if args.frames:
            fdir = out_dir / "frames"
            fdir.mkdir(exist_ok=True)
            for t, im in enumerate(imgs):
                Image.fromarray(im).save(fdir / f"{t:05d}.png")
            print(f"wrote {len(imgs)} frames to {fdir}")
        if args.gif:
            pics = [Image.fromarray(im) for im in imgs]
            pics[0].save(out_dir / "rollout.gif", format="GIF", save_all=True,
                         append_images=pics[1:], duration=args.gif_duration, loop=0)
            print(f"wrote {out_dir / 'rollout.gif'}")


if __name__ == "__main__":
    main()
