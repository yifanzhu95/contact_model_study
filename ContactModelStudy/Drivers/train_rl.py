#!/usr/bin/env python3
"""Train, resume, evaluate or check a C6 RL policy (RSL-RL PPO) on one contact model.

Ported from the RL handoff's ``scripts/rl.py`` (release
``rl-handoff-20261215-a2982cfc``). Model IDs here are this repo's: M1 stiff
MuJoCo, M2 MuJoCo, M3 ComFree, M4 XPBD, M5 Kamino, M6 ComFree-Sim, plus
``Multi`` for the shared five-backend policy. The handoff's own documents and
the registry's ``paper_id`` column use other numbers; see
``ContactModelStudy/RL/README.md``.

Each invocation writes one new run folder. It copies the recipe's modules from
``ContactModelStudy/RL/recipe`` into ``<out>/code`` (they import each other by
bare name), links the assets from ``scenes/rl``, records the plan in
``<out>/launch.json`` and, with ``--execute``, runs it in a subprocess on one
GPU. Without ``--execute`` it only prepares the folder.

Examples::

    python ContactModelStudy/Drivers/train_rl.py check --model M2 --out results/rl/check_m2
    python ContactModelStudy/Drivers/train_rl.py train --model M2 --updates 2 --out results/rl/m2_try --execute
    python ContactModelStudy/Drivers/train_rl.py train --model M6 --updates 1900 --out results/rl/m6_nominal --execute
    python ContactModelStudy/Drivers/train_rl.py resume --model M2 --from-stage results/rl/m2_try/stage \\
        --updates 100 --out results/rl/m2_more --execute
    python ContactModelStudy/Drivers/train_rl.py evaluate --actor results/rl/m2_more/stage/actor.pt \\
        --out results/rl/m2_eval --execute

Archived policies, parents and banks are not in the repo. A run that needs one
(``resume`` or ``evaluate`` of an archived endpoint, or a DR arm without
``--from-stage``) reads it from the extracted handoff folder named by
``--archive`` or ``CONTACT_RL_ARCHIVE``. Fresh nominal training needs nothing
from the archive.
"""
import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RECIPE = ROOT / "ContactModelStudy" / "RL" / "recipe"
ASSETS = ROOT / "scenes" / "rl"
CONFIGS = ROOT / "configs" / "rl"
REGISTRY = CONFIGS / "experiment_registry.csv"
#: Folders a run must never write into.
PROTECTED = (ROOT / "ContactModelStudy", ASSETS, CONFIGS)
sys.path.insert(0, str(RECIPE / "support"))
from release_inputs import read_pair  # noqa: E402

#: This repo's model IDs, as the registry's legacy_id column spells them.
MODELS = ("M1", "M2", "M3", "M4", "M5", "M6", "Multi")


def rows():
    with REGISTRY.open() as f:
        return list(csv.DictReader(f))


def registryModel(r):
    """A registry row's model in this repo's IDs."""
    return "Multi" if r["paper_id"] == "Multi" else r["legacy_id"]


def select(model, arm, seed):
    matches = [r for r in rows() if (registryModel(r), r["arm"], r["seed"]) == (model, arm, str(seed))]
    if len(matches) != 1:
        raise SystemExit(f"No unique archived configuration for {model}/{arm}/{seed}. See {REGISTRY}.")
    return matches[0]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(p):
    return json.loads(p.read_text())


def write(p, obj):
    p.write_text(json.dumps(obj, indent=2) + "\n")


def archivePath(archive, rel, what, cli):
    """``rel`` (a registry path) inside the archive, or a CLI error naming what needed it."""
    if archive is None:
        cli.error(f"{what} is in the RL handoff archive ({rel}). Pass --archive or set "
                  f"CONTACT_RL_ARCHIVE to the extracted Contact_Model_RL folder.")
    return (archive / rel).resolve()


def actor_identity(path):
    """Read TorchScript metadata without importing Torch or executing the actor."""
    if not path.is_file():
        raise ValueError(f"Actor file not found at {path}")
    digest = sha(path)
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if n.endswith("/extra/contract.json")]
        if len(names) != 1:
            raise ValueError("Expected one exported actor contract.")
        md = json.loads(z.read(names[0]))
    spec = md["spec"]
    if spec["training_model"] != md["model"]:
        raise ValueError("The actor and its specification identify different training backends.")
    if (spec["observation"]["actor_input"], spec["action"]["num_actions"]) != (159, 16):
        raise ValueError("The C6 evaluator requires 159 actor inputs and 16 actions.")
    if spec["task"]["goal_table_sha256"] != sha(ASSETS / "goals20.npz"):
        raise ValueError("The actor uses a different goal table.")
    registry = rows()
    archived = next((r for r in registry if r["actor_sha256"] == digest), None)
    if md["model"] == "MODEL_DR":
        model, arm = "Multi", "Mixed"
    elif md["model"] == "M5" and md.get("DR_arm") == "PG":
        if md.get("warm_start") is not True:
            raise ValueError("Only warm-start Kamino PG actors have a registered evaluation template.")
        model, arm = "M5", "warm_PG"
    else:
        model = md["model"] if any(r["legacy_id"] == md["model"] for r in registry) else None
        # Early M2 exports predate the arm field. Only a known file digest
        # can identify an otherwise ambiguous DR endpoint.
        arm = md.get("DR_arm")
        if not arm:
            arm = "nominal" if md["phase"] == "nominal" else (archived or {}).get("arm")
    if not model or not arm or md["phase"] != ("nominal" if arm == "nominal" else "DR"):
        raise ValueError("The actor contract does not identify a consistent C6 stage.")
    identity = (model, arm, int(md["seed"]))
    if archived and identity != (registryModel(archived), archived["arm"], int(archived["seed"])):
        raise ValueError("The actor contract conflicts with the experiment registry.")
    return identity, digest, int(md["completed_updates"])


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("mode", choices=["train", "resume", "evaluate", "check"])
    cli.add_argument("--model", choices=MODELS, help="this repo's model ID (default M2)")
    cli.add_argument("--arm", help="default nominal", choices=["nominal", "PG", "PGK", "G", "Mixed", "warm_PG"])
    cli.add_argument("--seed", type=int, help="default 21023; registered seeds are 21023, 21047, 21071")
    cli.add_argument("--updates", type=int, default=2, help="positive additional PPO update budget")
    cli.add_argument("--out", required=True, type=Path, help="new run directory")
    cli.add_argument("--device", default="0", help="one CUDA device index or UUID")
    cli.add_argument("--from-stage", type=Path, help="use this earlier local stage directory, e.g. results/rl/run/stage")
    cli.add_argument("--actor", type=Path, help="evaluate a trusted exported actor instead of the archived one")
    cli.add_argument("--spec", type=Path, help="override the selected starting spec in a new development run")
    cli.add_argument("--archive", type=Path, default=os.environ.get("CONTACT_RL_ARCHIVE"),
                     help="extracted RL handoff folder (Contact_Model_RL), for archived policies and parents; "
                          "default $CONTACT_RL_ARCHIVE")
    cli.add_argument("--execute", action="store_true", help="start GPU work; otherwise prepare only")
    args = cli.parse_args()
    if not __debug__:
        cli.error("Do not disable assertions.")
    archive = Path(args.archive).resolve() if args.archive else None
    if args.actor and args.mode != "evaluate":
        cli.error("--actor is for evaluation only.")
    actor_digest = actor_updates = None
    if args.actor:
        try:
            identity, actor_digest, actor_updates = actor_identity(args.actor.resolve())
        except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile) as error:
            cli.error(f"Invalid actor file. {error}")
        for field, value in zip(("model", "arm", "seed"), identity):
            if getattr(args, field) not in (None, value):
                cli.error(f"--{field} conflicts with the actor contract. Expected {value}.")
            setattr(args, field, value)
    else:
        args.model = args.model if args.model is not None else "M2"
        args.arm = args.arm if args.arm is not None else "nominal"
        args.seed = 21023 if args.seed is None else args.seed
    r = select(args.model, args.arm, args.seed)
    out = args.out.resolve()
    if out.exists() or any(out.is_relative_to(p) for p in PROTECTED):
        cli.error("Choose a new run directory outside ContactModelStudy/, scenes/rl and configs/rl. "
                  "Existing results are never reused.")
    training = args.mode in ("train", "resume")
    if args.from_stage and not training:
        cli.error("--from-stage is for training only.")
    if training and ((args.model == "M5" and args.arm == "warm_PG") or (args.mode == "resume" and args.model == "Multi")):
        cli.error("Distributed Kamino and Mixed restart require their native collectors. "
                  "See ContactModelStudy/RL/docs/CONTINUING_DEVELOPMENT.md.")
    if args.updates < 1 or not args.device.strip() or "," in args.device:
        cli.error("Choose a positive update count and one device.")
    if args.spec and not training:
        cli.error("Only training reads a custom spec. Evaluation uses the embedded contract.")
    specfile = (args.spec or CONFIGS / Path(r["config"]).name).resolve()
    spec = load(specfile)
    legacy = r["legacy_id"]
    if spec["training_model"] != ("MODEL_DR" if args.model == "Multi" else legacy):
        cli.error("Spec does not match the selected training backend.")
    if args.mode == "train" and args.arm == "nominal" and args.from_stage:
        cli.error("Use resume for a same-stage continuation.")
    if training and args.model == "Multi" and args.from_stage:
        cli.error("Mixed runs start fresh.")
    if args.model == "M3" and args.mode != "check":
        print("warning: the handoff trained M3 on its own patched comfree_warp_v1 (geometry-index repair; "
              "ContactModelStudy/RL/LICENSES/MODIFICATIONS.md). This run uses the installed one.", file=sys.stderr)
    checkpoint, start, receipt_id = None, 0, None
    same = args.mode == "resume"
    if training and (same or r["parent"] or args.from_stage):
        if args.from_stage:
            parent = args.from_stage.resolve()
        else:
            rel = r["policy_dir"] if same else r["parent"]
            parent = archivePath(archive, rel, "The archived parent stage" if not same else "The archived endpoint", cli)
        try:
            checkpoint, _, start, receipt_id = read_pair(parent)
            if args.from_stage:
                md = load(parent / "manifest.json")["metadata"]
                desired = (args.seed, legacy, args.arm if same else "nominal")
                required_phase = "nominal" if desired[2] == "nominal" else "DR"
                if (md["seed"], md["model"], md["DR_arm"]) != desired or md["phase"] != required_phase:
                    cli.error("Input stage must match model, stage and seed.")
        except (OSError, KeyError, TypeError, ValueError) as error:
            cli.error(f"Invalid input stage. {error}")
    policy = None
    if args.mode == "evaluate":
        if args.actor:
            policy = args.actor.resolve()
        else:
            policy = archivePath(archive, r["policy_dir"], "The archived actor", cli) / "actor.pt"
            if not policy.is_file() or sha(policy) != r["actor_sha256"]:
                cli.error("Archived actor is missing or its checksum has changed.")
            actor_digest, actor_updates = r["actor_sha256"], int(r["total_updates"])
    out.mkdir(parents=True)
    lane = out / "code"
    lane.mkdir()
    # Preserve the recipe's flat import names and keep generated outputs out of the package.
    groups = ["support", "training", "multi", "environments", "domains", "evaluation"]
    if args.model == "M1":
        groups.append("profiles/stiff")
    if args.arm == "G":
        groups.append("profiles/geometry")
    for group in groups:
        for f in (RECIPE / group).glob("*.py"):
            dest = out if f.name == "verify_qualification_CPU.py" else lane
            shutil.copyfile(f, dest / f.name)
    if legacy == "M3":
        # Single ComFree uses per-world mesh indices. Mixed uses homogeneous subpools.
        shutil.copyfile(RECIPE / "profiles/stiff/mesh_bank.py", lane / "mesh_bank.py")
    for name in ["models", "mesh_assets", "initialization_xy"]:
        (lane / name).symlink_to(ASSETS / name, target_is_directory=True)
    write(lane / "campaign.json", {"training_abort_requested": False})
    shutil.copyfile(CONFIGS / "G_only_contract.json", lane / "G_only_contract.json")
    phase = "nominal" if args.arm == "nominal" else "DR"
    stage = out / "stage"
    target = start + args.updates
    # The three M1 nominal parents used a 2% per-update cap. Their DR children removed it.
    capped = args.model == "Multi" or (args.model == "M1" and phase == "nominal")
    controls = dict(execution_enabled=bool(args.execute and training),
                    seed=args.seed, allowed_seeds=[args.seed], same_phase=same,
                    max_wall_seconds=None, target_updates=target,
                    max_excluded_fraction_per_update=0.02 if capped else None,
                    preserve_original_stopping=True, validate_first_two=args.model == "M1" and not same,
                    nominal_parent_checkpoints={str(args.seed): str(checkpoint)},
                    scientific_spec_sha256=sha(specfile))
    write(out / "runtime_controls.json", controls)
    write(out / "adaptive_context.json", dict(history=str(out / "history.json"), phase=phase,
                                              semantic_start=start + 1, chunk_target=target,
                                              run_id=r["run_id"] + "_local"))
    env = {k: v for k, v in os.environ.items() if not k.startswith("RL_")}
    env.update(CONTACT_RL_ROOT=str(ROOT), RL_CLOUD_ROOT=str(ROOT), RL_CLOUD_PYTHON=sys.executable,
               RL_FINAL_MODELS=str(ASSETS / "models"), RL_DR_ARM=args.arm, RL_STOP_FILE=str(out / "STOP"),
               RL_ADAPTIVE_CONTEXT=str(out / "adaptive_context.json"), NODR_PHYSICS_STACK="unified314",
               CUDA_VISIBLE_DEVICES=args.device if args.mode != "check" else "",
               WARP_CACHE_PATH=str(out / "warp_cache"), OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1",
               # The recipe's modules, then this repo (ContactModelStudy). ComFree comes from the env.
               PYTHONPATH=os.pathsep.join(map(str, [lane, ROOT])))
    if receipt_id:
        env["RL_PARENT_RECEIPT_SHA256"] = receipt_id
    entry = "run_runtime" if args.model == "M1" else "run"
    if args.model == "Multi":
        entry = "run_mixed"
    cmd = [sys.executable, "-B"]
    if args.mode == "check":
        shutil.copyfile(RECIPE / "check_runtime.py", lane / "check_runtime.py")
        cmd += [str(lane / "check_runtime.py"), entry]
    elif training:
        if args.model == "Multi":
            shutil.copyfile(specfile, out / "full_model_spec.json")
            cmd += [str(lane / "run_mixed.py"), "--output", str(stage)]
        else:
            shutil.copyfile(specfile, out / "spec.json")
            cmd += [str(lane / (entry + ".py")), "--output", str(stage), "--spec", str(out / "spec.json"),
                    "--seed", str(args.seed), "--phase", phase, "--target-units", str(target)]
            if checkpoint:
                cmd += ["--checkpoint", str(checkpoint)]
    else:
        cmd += [str(lane / "evaluate_recipe.py"), "--actor", str(policy), "--output", str(stage),
                "--model", "M5", "--starts", "32", "--envs", "640", "--bank",
                str(ASSETS / "initialization_xy/validation.npz")]
    info = dict(mode=args.mode, model=args.model, template=r["run_id"], groups=groups, command=cmd,
                offset=start, additional_budget=args.updates if training else None,
                executable=args.execute or args.mode == "check",
                code={p.name: sha(p) for p in sorted(lane.glob("*.py"))})
    if receipt_id:
        info["parent_receipt_sha256"] = receipt_id
    if actor_digest:
        info.update(actor_sha256=actor_digest, actor_updates=actor_updates)
    write(out / "launch.json", info)
    print(f"{r['run_id']} | {args.mode} | {out}", flush=True)
    if args.mode == "check" or args.execute:
        subprocess.run(cmd, cwd=lane, env=env, check=True)
    else:
        print("Prepared only. Use --execute and a fresh --out path to run on GPU.")


if __name__ == "__main__":
    main()
