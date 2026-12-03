"""Time evaluation batch shapes on development tasks; final tasks are never used."""
from dataclasses import replace

from .engine import Engine
from .evaluation import panel
from .protocol import post_config, fork_identity
from .state import load_state, restore


def evaluation_shapes(cfg, protocol, root, identity):
    cfg = post_config(cfg,protocol)
    engine = Engine(cfg)
    try:
        state,_ = load_state(root/'prefixes'/f's{cfg.seed}'/'state.pt',fork_identity(identity,cfg.seed))
        profiles = []
        # Changed rules at the common fork keep episodes at the horizon and
        # provide conservative timing for either physical regime.
        for tasks,seeds in sorted({(protocol.probe_tasks,protocol.probe_seeds),
                                   (protocol.final_tasks,protocol.final_seeds)}):
            restore(state,engine.policy,engine.optimizer,engine.task_rng,engine.update_rng)
            score = panel(engine.policy,cfg,replace(protocol,probe_tasks=tasks,probe_seeds=seeds),'novelty')
            profiles.append({'tasks_per_stream':tasks,'streams':len(seeds),
                'split':'valid_seen','seconds':score['seconds'],
                'steps':sum(r['steps'] for repeat in score['repeats'] for r in repeat['per_task']),
                'horizon':cfg.eval.max_steps})
        return {'profiles':profiles,'startup_seconds':engine.startup_seconds,
                'note':'Real probe/final batch shapes measured on development layouts at the common fork; no final tasks or learning outcomes used.'}
    finally:
        engine.close()
