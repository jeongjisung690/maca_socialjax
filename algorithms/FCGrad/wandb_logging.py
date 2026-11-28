"""W&B logging with explicit environment axes and safe equal-step records."""

import json


def start_run(config, output, mode):
    if config["WANDB_MODE"] == "disabled":
        return None
    import wandb

    identity_path = output / "wandb_run.json"
    identity = json.loads(identity_path.read_text()) if identity_path.exists() else {}
    if identity and identity["project"] != config["PROJECT"]:
        raise ValueError("Existing output directory belongs to another W&B project")
    run_id = config.get("WANDB_ID") or identity.get("id")
    entity = config["ENTITY"] or identity.get("entity")
    run = wandb.init(project=config["PROJECT"], entity=entity, config=config, dir=str(output),
                     name=config.get("WANDB_NAME") or f"{mode}_cleanup_seed{config['SEED']}",
                     id=run_id, resume="allow" if run_id else None, mode=config["WANDB_MODE"])
    run.define_metric("env_step")
    run.define_metric("actor_env_step")
    for namespace in ("train", "validation", "test"):
        run.define_metric(f"{namespace}/*", step_metric="env_step")
    config["WANDB_ID"] = run.id
    run.config.update({"WANDB_ID": run.id}, allow_val_change=True)
    identity = dict(id=run.id, project=run.project, entity=run.entity,
                    url=run.url, mode=config["WANDB_MODE"])
    identity_path.write_text(json.dumps(identity, indent=2))
    print("WANDB " + json.dumps(identity), flush=True)
    return run


def log_record(run, namespace, record, warmup_steps):
    if run is None:
        return
    step = int(record["env_step"])
    payload = {f"{namespace}/{key}": value for key, value in record.items()
               if isinstance(value, (float, int))}
    payload.update(env_step=step, actor_env_step=max(0, step - warmup_steps))
    # W&B's internal history index advances independently. Train, validation and
    # final test may share an environment step, without dropping any record.
    run.log(payload)
