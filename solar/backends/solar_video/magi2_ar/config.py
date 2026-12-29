"""Configuration contract for the experimental native MAGI-2 backend."""

from solar.errors import ConfigurationError


def validate(config):
    model, data, dist, train = (config[k] for k in ("model", "data", "distributed", "train"))

    def require(ok, label):
        if not ok:
            raise ConfigurationError(f"MAGI-2 requires {label}")

    require(
        model.get("training_mode") == "full" and model.get("torch_dtype") == "bfloat16",
        "full training with bfloat16 compute",
    )
    require(
        model.get("checkpoint_path") and model.get("architecture_config"),
        "weights and architecture config",
    )
    require(
        data.get("shot_mode") == "multi" and data.get("window_sampling") == "rotate",
        "multi-shot rotating windows",
    )
    require(
        data.get("input_mode") == "preencoded"
        and data.get("format") == "webdataset"
        and data.get("index_root"),
        "preencoded WebDataset",
    )
    chunk = data["chunking"]
    require(
        chunk["mode"] in {"fixed", "variable"}
        and chunk["duration_sec"] > 0
        and 0 < chunk["min_duration_sec"] <= chunk["max_duration_sec"],
        "valid chunk durations",
    )
    sp = dist["sequence_parallel_size"]
    world = dist["world_size"]
    require(
        sp == dist["expert_parallel_size"] == 8 and world > sp and world % sp == 0,
        "SP=EP=8 and multiple data parallel replicas",
    )
    require(
        train.get("forcing_mode") == "upgraded_df"
        and train["coupled_av_timesteps"] is True
        and train["stage"] == "stage1"
        and train["objective"] == "flow_matching"
        and train["causal_mode"] == "teacher_forcing",
        "Stage 1 teacher forcing",
    )
    require(
        train["micro_batch_size"] == train["gradient_accumulation_steps"] == 1
        and train["global_batch_size"] == world // sp,
        "one sample per replica",
    )
    require(
        min(
            train["max_steps"],
            train["sequence_packing"]["max_tokens_per_rank"],
            config["checkpoint"]["interval"],
            train["video_timestep_shift"],
            train["audio_timestep_shift"],
        )
        > 0,
        "positive budget, shifts and intervals",
    )
    require(train["audio_loss_weight"] > 0, "both video and audio supervision")
    cfg = train["inverse_cfg"]
    require(not cfg["enabled"] or data.get("empty_text_path"), "an empty prompt for inverse CFG")
    require(
        min(cfg["scale"], cfg["audio_scale"]) >= 1 and 0 <= cfg["sigma_min"] <= 1,
        "valid inverse guidance",
    )
    require(type(train.get("stream_activations", False)) is bool, "boolean stream_activations")
    require(type(train.get("freeze_router", False)) is bool, "boolean freeze_router")
    require(
        type(train.get("freeze_routed_experts", False)) is bool, "boolean freeze_routed_experts"
    )
    limits = train["sequence_packing"].get("initial_token_budgets", [])
    require(
        isinstance(limits, list)
        and all(
            type(n) is int and 0 < n <= train["sequence_packing"]["max_tokens_per_rank"]
            for n in limits
        ),
        "positive initial token budgets within the per-rank maximum",
    )
    opt = train["optimizer"]
    require(
        opt["learning_rate"] > 0 and opt["gradient_clip"] > 0 and opt["warmup_steps"] >= 0,
        "a positive learning rate and clip threshold",
    )
