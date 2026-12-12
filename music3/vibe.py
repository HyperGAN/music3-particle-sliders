"""Bind the shared music vibe workflow to the Music3 prefill and waveform lanes."""

import json
from functools import partial
from pathlib import Path

from . import native_assets as assets


def teacher_rows(selected):
    # The approved response binding reads the deterministic audio-start hidden
    # state. Music3 frame feedback contains RVQ embeddings, not token-ID rows.
    return [
        dict(neutral=row["case"]["neutral"], positive=row["winner"]["caption"],
             lyrics=row["case"]["lyrics"])
        for row in selected
    ]


def host(options, *, check=False):
    from particle_sliders_vibe import digest, file_digest
    from particle_sliders_vibe.music_native import NativeMusicHost, check_native_sampler, write_candidate
    from .sample import MODEL, _configure_raw_worker

    from particle_sliders.paired_profiles import ARCHIVED, FRESH

    # Fresh fits train the joint2 winner; the archived cycle28 profile stays selectable.
    profile = options.get("formulation", FRESH)
    backends = {FRESH: "music3-joint2", ARCHIVED: "music3-anima-v2"}
    if profile is not None and profile not in backends:
        raise ValueError("Unknown native audio formulation")
    rates = {"lr", "d_lr_mult", "prior_lr_mult", "preset"}
    if set(options) - {"model_dir", "device", "manifest", "manifest_sha256"} - rates - {"formulation"}:
        raise ValueError("Unknown Music3 vibe runtime option")
    root = Path(options["model_dir"]).resolve(strict=True)
    sample = dict(model_dir=str(root), device=options.get("device", "cuda:0"))
    # The historical response backend used a separate staged manifest.
    # Joint2 verifies the native files against its packaged byte lock.
    if not profile or "manifest" in options or "manifest_sha256" in options:
        manifest = Path(options.get("manifest", root / "qualification-manifest.json")).resolve(strict=True)
        lock = json.loads(assets.LOCK.read_text())
        sample.update(manifest=str(manifest), manifest_sha256=options.get("manifest_sha256", lock["staged_manifest_sha256"]))
        if profile and file_digest(manifest) != sample["manifest_sha256"]:
            raise ValueError("Music3 qualification manifest digest differs")
    fit = dict(sample, base_precision="bfloat16", native_numerical_profile=assets.PROFILE,
               pg_source_profile=assets.PG_PROFILE, penalty_input_domain="continuous",
               checkpointing=True, **{key: options[key] for key in rates if key in options})

    if profile:
        from particle_sliders import anima_v2_audio, joint2_audio
        audio = joint2_audio if profile == FRESH else anima_v2_audio
        fit.pop("native_numerical_profile")
        fit.update(formulation=profile, pg_source_profile=audio.SOURCE)
        audio.validate(fit)

    def configure():
        _configure_raw_worker(None, strict=True)

    if check:
        configure()
        if profile is None:
            assets.verify_native(fit)
        check_native_sampler("music3.sample", MODEL, sample)

    # The native LM lock binds caption packing and weight shards. Bind the
    # full acoustic stages and modular configuration used for finished clips.
    acoustic = {}
    for component in ("condition_encoder", "rvq_depth_decoder", "scheduler", "transformer", "vocoder"):
        acoustic.update({f"{component}/{name}": sha
                         for name, sha in assets.source_files(root / component).items()})
    acoustic["modular_model_index.json"] = file_digest(root / "modular_model_index.json")
    identity = dict(revision=assets.MODEL_REVISION, profile=profile or assets.PROFILE,
                    asset_lock_sha256=file_digest(assets.LOCK), acoustic_sha256=digest(acoustic),
                    sampler_sha256=file_digest(Path(__file__).with_name("sample.py")),
                    response="native_audio_start_prefill")
    native = {}
    if profile == FRESH:
        from .joint2 import BACKEND
        native = dict(open_fit=BACKEND.open, export=partial(write_candidate, model=MODEL))
    return NativeMusicHost(MODEL, backends[profile] if profile else "music3", "music3.sample", sample, fit, identity,
                           configure, teacher_rows, **native)



def main():
    from particle_sliders_vibe.music_cli import product_main
    from .merge import MODEL
    return product_main(MODEL)


if __name__ == "__main__":
    main()
