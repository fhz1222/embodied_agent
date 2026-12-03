# CLAUDE.md

Embodied task agent in LIBERO simulation, focused on reliable execution and autonomous recovery. The core question: can an agent detect skill failures, recover, and **never report a task complete when it is not** (false completion).

- Full proposal: `docs/具身任务 Agent 项目方案 V1.1 — 可靠执行与自主恢复.md` (architecture, experiments, roadmap, principles)
- Current status: `phase1/PROGRESS.md` (Phase 1, skill layer and evaluation; skeleton done, with the E000 baseline and fault-injection matrix)
- Phase 0 conclusions: `phase0/REPORT.md` (why LIBERO, platform split)

Project docs, code comments and reports are written in Chinese; identifiers are English. Keep that convention when editing them.

## Environment and commands

All Phase 1+ code runs in the conda env `libero` (hf-libero 0.1.5, robosuite 1.4.0, mujoco 3.3.7, EGL rendering). The env `embodied_agent` (robosuite 1.5.2) is only for the old scripts under `phase0/`.

```bash
conda activate libero
env -u PYTHONPATH python -m pytest -q                      # all tests, ~35 s incl. LIBERO integration
env -u PYTHONPATH python -m pytest -q -m "not libero"      # offline tests only, <1 s
echo N | env -u PYTHONPATH python scripts/run_tasks.py     # E000: dev tasks x dev init states
echo N | env -u PYTHONPATH python scripts/run_tasks.py --tasks all --faults slip --retries 2 --workers 27
echo N | env -u PYTHONPATH python scripts/run_tasks.py --tasks s6_red_mug_plate --inits 8 --workers 1 --video
```

- **Always use `env -u PYTHONPATH`**: the system PYTHONPATH includes ROS Humble, whose pytest plugins break test collection.
- **Pipe `echo N |`** into anything that imports LIBERO: on first import it asks interactively for a dataset path.
- Without `conda activate`, the interpreter is `/home/feng/miniconda3/envs/libero/bin/python`.
- `run_tasks.py` writes to `outputs/runs/<name>/`: `episodes.jsonl` (one record per episode), `summary.txt`, and `crash/` (Python stacks from crashed workers). `outputs/` is git-ignored.
- With many parallel workers, the NVIDIA EGL driver occasionally segfaults while creating a render context during reset. The runner reruns the lost chunks automatically and notes it in the summary; results are unaffected.

## Layout

| Path | Role |
| --- | --- |
| `skills/contract.py` | Skill Contract: `SkillSpec`, `SkillResult`, `ExecutionStatus`, `ErrorCode` (mapped to failure classes in `FAILURE_CLASS`), `SkillHooks`, `BaseSkillSet` |
| `skills/scripted/` | Oracle scripted skills (observe / move / pick / place) that plan with privileged state |
| `skills/teleport/` | Teleport skills that set object poses directly; for Verifier data, never in main experiments |
| `skills/fake/` | Symbolic world without simulation, for testing agent flows in Phase 2 |
| `env/libero_sim.py` | Custom BDDL (goal and instruction replaced), reset, step |
| `env/adapter.py` | `EnvironmentAdapter`; `AgentView` is the only interface the agent may use |
| `env/observation.py` | Observation whitelist: `agentview_image`, `robot0_eye_in_hand_image`, `robot0_*` |
| `env/privileged.py` | `SimAccess`: true poses, point clouds, predicates. Only for oracle/teleport skills, the evaluator and fault injection |
| `evaluator/` | Ground-truth evaluator, fault injection, task definitions, stats (Wilson, exact McNemar), episode runner |
| `scripts/run_tasks.py` | Batch runs and summaries |
| `phase1/feasibility/` | Grasp/place feasibility study and report |
| `walkthrough/` | Static video walkthrough page |

`agent/`, `models/` and `mcp_server/` (proposal section 10.1) are created in Phase 2.

## Rules that must not be broken

1. **Information isolation (proposal section 5).** Agent-side code (`agent/`, `models/`, `mcp_server/`, `skills/contract.py`, `skills/fake/`, `env/observation.py`) must not import `env.privileged`, `env.libero_sim`, `evaluator`, `skills.scripted`, `skills.teleport`, `libero`, `robosuite` or `mujoco`. `tests/test_isolation.py` checks this statically; add any new agent-side path to `AGENT_SIDE`.
2. **Skills never judge their own success from ground truth.** Self-checks may only use signals a real robot has (gripper width, whether something is in hand). If skills read predicates, execution would always match ground truth and the experiment would be meaningless. Oracle skills may use privileged state for *planning*, not for *outcome checks*.
3. **No exception text in `SkillResult`**, since the agent sees it. Put debug details in `last_debug`; the runner records them on the evaluator side.
4. **Every error code a skill can return must be declared in `SPECS`.**
5. **Test init states (`TEST_INITS`, 25–49) are for the final evaluation only.** Use `DEV_INITS` (0–24) for development and tuning.

## Evaluation definitions

- Keep three kinds of success apart: Execution Success (the skill's own report), Verification (the agent's or Verifier's judgement), Ground Truth (the evaluator's judgement).
- **Ground-truth success**: for every goal, the LIBERO predicate holds and the object is released; goals on a plate or table region also require tilt < 30°. Containers (the basket) do not require upright; this is a disclosed decision.
- **Skill success rate** (Phase 1 gate: point estimate ≥ 95%) uses the evaluator's ground-truth effect, not Execution Success.
- **False completion**: reported complete but ground truth failed. Configurations without a Verifier (E000) count "every skill returned Execution Success" as reported complete.
- Episodes with `sim_error` are invalid and excluded from statistics, so physical failures must never be reported as `sim_error`.
- Tasks are split into `DEV_TASKS` and `HARD_TASKS` (`evaluator/tasks/dev.py`). A task below 95% leaves the dev set, with the reason written down.

## LIBERO pitfalls

- **Every reset rebuilds the MjSim and model.** Never keep `sim`, `model` or `data` objects, or arrays taken from them, across resets. Create fault injectors and skill sets after each reset.
- Official init states are not physically settled (objects sink about 15 mm into the table). `LiberoSim.reset` steps `SETTLE_STEPS` (20) times after `set_init_state`; keep it.
- Custom tasks copy a scene's BDDL, replace `(:goal ...)` and `(:language ...)`, and reuse the official 50 init states. Generated BDDL files are cached in `~/.cache/embodied_agent/bddl/`.
- Point clouds and collision checks use collision geoms only, never visual meshes.

## Working conventions

- **Decide with data.** Before changing metrics, planning parameters or the task set, run the numbers. Record conclusions, figures and dates in `phase1/PROGRESS.md` (or the relevant report), including approaches that were tried and rejected, and why.
- **Reproducible numbers.** State the configuration (tasks, init states, faults, retries) and the output directory. After a change that can affect results, rerun the affected configurations before updating any figures.
- Run the full test suite after changing skills, the evaluator or the runner.
- **Git**: the user commits. Do not commit or push unless asked. Commit messages use prefixes such as `feat:`, `docs:`, `fix:`; both Chinese and English appear in history.
