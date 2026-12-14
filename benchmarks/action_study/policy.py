"""Independent diagnostic commands; never perform best-of-K action selection."""
from contextlib import contextmanager
import time

from empg.policy import LLMPolicy
from .method import canonical_action, action_entropy


class ActionPolicy(LLMPolicy):
    probe_count = 4

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.probes_enabled = True
        self.clear_measurements()

    def clear_measurements(self):
        self.measurements = {}
        self.probe_seconds = 0.

    @contextmanager
    def without_probes(self):
        previous = self.probes_enabled
        self.probes_enabled = False
        try:
            yield
        finally:
            self.probes_enabled = previous

    def generate(self, prompts, greedy=False):
        if not self._in_generation:
            with self.generation():
                return self.generate(prompts, greedy=greedy)
        # The executed action has exactly the original request identity and RNG
        # stream. Probe identities cannot collide with (task, occurrence) pairs.
        result = super().generate(prompts, greedy=greedy)
        if not self.probes_enabled:
            return result
        if greedy or self.cfg.temperature != 1. or self._request_context is None:
            raise ValueError('Training probes require stable temperature-one sampling')
        identities, turn = self._request_context
        calls = self._sampling_calls
        repeated = [p for p in prompts for _ in range(self.probe_count)]
        probe_ids = [(identity, 'diagnostic', j) for identity in identities for j in range(self.probe_count)]
        started = time.perf_counter()
        try:
            with self.request_context(probe_ids, turn):
                _, responses, texts = super().generate(repeated, greedy=False)
        finally:
            self._sampling_calls = calls
        self.probe_seconds += time.perf_counter()-started
        for i, identity in enumerate(identities):
            offset = i*self.probe_count
            raw = texts[offset:offset+self.probe_count]
            commands = [canonical_action(t) for t in raw]
            key = (*identity, turn)
            if key in self.measurements:
                raise ValueError('Duplicate diagnostic identity within a training round')
            self.measurements[key] = {'prompt_ids': result[0][i], 'response_ids': result[1][i],
                'probe_response_ids': responses[offset:offset+self.probe_count],
                'probe_texts': raw, 'commands': commands, 'action_entropy': action_entropy(commands),
                'invalid_probes': commands.count('<invalid>'),
                'truncated_probes': sum(self.truncated(r) for r in responses[offset:offset+self.probe_count])}
        return result
