"""Audited constrained greedy fallback for the pinned MuScriptor token grammar.

Only fallback generation uses these rules. Teacher-forced tie prompts are never
changed, model logits are computed normally, and EOS is never forced. The context
must surround consumption of the transcription generator. No upstream source is
modified, and no chart timing or chart features enter these constraints.
"""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager

import numpy as np
import torch


POLICY_ID = "muscriptor_constrained_greedy_monotonic_nonduplicate_v1"


class ChunkGrammar:
    """One five-second chunk's local grammar; all token values stay unchanged."""
    def __init__(self, vocab, eos_id):
        self.vocab, self.eos_id = vocab, int(eos_id)
        self.prologue, self.tick, self.program, self.velocity = True, 0, None, None
        self.tie_notes, self.pitch_actions, self.drum_hits = set(), set(), set()
        self.indices = {}
        for index, event in enumerate(vocab):
            self.indices.setdefault(event.type, []).append(index)
        self.indices = {key: np.asarray(value, dtype=np.int64) for key, value in self.indices.items()}
        self.values = np.asarray([event.value for event in vocab], dtype=np.int64)
        self.lookup = {(event.type, event.value): index for index, event in enumerate(vocab)}
        if vocab[self.eos_id].type != "EOS":
            raise ValueError("Tokenizer EOS identity differs from the pinned vocabulary")

    def reason(self, token):
        if int(token) < 0 or int(token) >= len(self.vocab):
            return "reserved_token"
        event = self.vocab[int(token)]
        kind, value = event.type, event.value
        if self.prologue:
            if kind == "tie":
                return None
            if kind == "program":
                return "redundant_program" if value == self.program else None
            if kind == "pitch":
                if self.program is None:
                    return "prologue_pitch_without_program"
                return "duplicate_tie_pitch" if (self.program, value) in self.tie_notes else None
            return "invalid_prologue_token"
        if token == self.eos_id:
            return None
        if kind == "shift":
            return "nonincreasing_shift" if value <= self.tick else None
        if kind == "program":
            return "redundant_program" if value == self.program else None
        if kind == "velocity":
            return "redundant_velocity" if value == self.velocity else None
        if kind == "pitch":
            if self.program is None or self.velocity is None:
                return "pitch_without_program_or_velocity"
            key = (self.program, value, self.tick, self.velocity)
            return "duplicate_pitch_action" if key in self.pitch_actions else None
        if kind == "drum":
            return "duplicate_drum_hit" if (value, self.tick) in self.drum_hits else None
        return "invalid_body_token"

    def allowed(self):
        result = np.zeros(len(self.vocab), dtype=np.bool_)
        kinds = ("program", "pitch", "tie") if self.prologue else ("shift", "program", "velocity", "pitch", "drum", "EOS")
        for kind in kinds:
            result[self.indices.get(kind, [])] = True
        if self.program is not None:
            token = self.lookup.get(("program", self.program))
            if token is not None:
                result[token] = False
        pitches = self.indices.get("pitch", [])
        if self.prologue:
            if self.program is None:
                result[pitches] = False
            else:
                for program, pitch in self.tie_notes:
                    if program == self.program:
                        result[self.lookup[("pitch", pitch)]] = False
        else:
            shifts = self.indices.get("shift", [])
            result[shifts] = self.values[shifts] > self.tick
            if self.velocity is not None:
                result[self.lookup[("velocity", self.velocity)]] = False
            if self.program is None or self.velocity is None:
                result[pitches] = False
            else:
                for program, pitch, tick, velocity in self.pitch_actions:
                    if (program, tick, velocity) == (self.program, self.tick, self.velocity):
                        result[self.lookup[("pitch", pitch)]] = False
            for pitch, tick in self.drum_hits:
                if tick == self.tick:
                    result[self.lookup[("drum", pitch)]] = False
            result[self.eos_id] = True
        return result

    def observe(self, token):
        """Observe emitted (including forced) tokens without changing any token."""
        event = self.vocab[int(token)]
        kind, value = event.type, event.value
        if self.prologue:
            if kind == "program":
                self.program = value
            elif kind == "pitch" and self.program is not None:
                self.tie_notes.add((self.program, value))
            elif kind == "tie":
                self.prologue, self.velocity = False, None
            return
        if kind == "shift" and value > 0:
            self.tick = value
        elif kind == "program":
            self.program = value
        elif kind == "velocity":
            self.velocity = value
        elif kind == "pitch" and self.program is not None and self.velocity is not None:
            self.pitch_actions.add((self.program, value, self.tick, self.velocity))
        elif kind == "drum":
            self.drum_hits.add((value, self.tick))


@contextmanager
def constrained_generation(transcriber):
    """Patch only this model instance; yield JSON-serializable intervention audit.

    Supports the pinned transcriber's batch-one, greedy, beam-one path. EOS is
    available throughout the body; the prologue must first close with ``tie``.
    Every fallback-selected token is still the highest-logit legal model token.
    """
    model, tokenizer = transcriber._model, transcriber._tokenizer
    original_generate, original_logits = model.generate, model._compute_logits
    absent = object()
    local_originals = {name: vars(model).get(name, absent) for name in ("generate", "_compute_logits")}
    diagnostics = {"policy": POLICY_ID, "chunks": [], "total_interventions": 0,
                   "total_emitted_tokens": 0, "total_forced_tokens": 0, "interventions_by_reason": {}}
    active = {"grammar": None, "chunk": None, "pending": None}
    counter = Counter()

    def compute_logits(*args, **kwargs):
        logits = original_logits(*args, **kwargs)
        grammar, chunk = active["grammar"], active["chunk"]
        if grammar is None or logits.ndim != 2 or logits.shape[0] != 1 or logits.shape[1] < len(tokenizer._vocab):
            raise ValueError("Constrained generation requires one active batch-one vocabulary logit row")
        # The published model has two reserved output columns beyond the event
        # vocabulary. Keep them forbidden even if an upstream mask changes.
        allowed = np.zeros(logits.shape[1], dtype=np.bool_)
        allowed[:len(tokenizer._vocab)] = grammar.allowed()
        winner = int(logits.argmax(dim=-1).item())
        masked = logits.masked_fill(torch.as_tensor(~allowed, device=logits.device)[None, :], -torch.inf)
        if not bool(torch.isfinite(masked).any()):
            raise ValueError("No finite legal token remains; refusing to manufacture EOS")
        if not allowed[winner]:
            event = tokenizer._vocab[winner] if winner < len(tokenizer._vocab) else None
            active["pending"] = {"position": chunk["emitted_tokens"],
                                 "phase": "prologue" if grammar.prologue else "body",
                                 "reason": grammar.reason(winner), "rejected_token_id": winner,
                                 "rejected_type": event.type if event is not None else "reserved",
                                 "rejected_value": int(event.value) if event is not None else winner}
        else:
            active["pending"] = None
        return masked

    def generate(*args, **kwargs):
        if args:
            raise ValueError("Pinned constrained generation expects keyword arguments")
        if active["grammar"] is not None:
            raise RuntimeError("Concurrent generation on one constrained model is unsupported")
        prompt, conditions = kwargs.get("prompt"), kwargs.get("conditions", [])
        batch = kwargs.get("num_samples")
        if batch is None:
            batch = len(conditions) if conditions else (prompt.shape[0] if prompt is not None else 1)
        if batch != 1 or kwargs.get("beam_size", 1) != 1 or kwargs.get("use_sampling", True):
            raise ValueError("Constrained fallback requires batch_size=1, beam_size=1 and greedy decoding")
        if kwargs.get("early_stop_on_token") != tokenizer.eos_id:
            raise ValueError("Constrained fallback requires the tokenizer's ordinary EOS stop token")
        prompt_tokens = [] if prompt is None else prompt.detach().cpu().tolist()[0]
        if any(token < 0 or token >= len(tokenizer._vocab) for token in prompt_tokens):
            raise ValueError("Only the pinned fully forced tie prompt is supported")
        grammar = ChunkGrammar(tokenizer._vocab, tokenizer.eos_id)
        chunk = {"chunk_index": len(diagnostics["chunks"]), "forced_prompt_tokens": len(prompt_tokens),
                 "emitted_tokens": 0, "eos_emitted": False, "interventions": []}
        diagnostics["chunks"].append(chunk)
        active.update(grammar=grammar, chunk=chunk, pending=None)
        try:
            for step in original_generate(**kwargs):
                if step.numel() != 1:
                    raise ValueError("Constrained fallback received a multi-row token step")
                token = int(step.item())
                position = chunk["emitted_tokens"]
                forced = position < len(prompt_tokens)
                if forced:
                    if token != prompt_tokens[position]:
                        raise ValueError("The upstream generator changed a forced prompt token")
                    diagnostics["total_forced_tokens"] += 1
                elif grammar.reason(token) is not None:
                    raise ValueError(f"Generator emitted an illegal constrained token: {grammar.reason(token)}")
                if active["pending"] is not None and not forced:
                    intervention = {**active["pending"], "selected_token_id": token}
                    chunk["interventions"].append(intervention)
                    counter[intervention["reason"]] += 1
                    diagnostics["total_interventions"] += 1
                    diagnostics["interventions_by_reason"] = dict(counter)
                active["pending"] = None
                grammar.observe(token)
                chunk["emitted_tokens"] += 1
                chunk["eos_emitted"] |= token == tokenizer.eos_id
                diagnostics["total_emitted_tokens"] += 1
                yield step
        finally:
            chunk["generated_tokens"] = chunk["emitted_tokens"] - min(chunk["emitted_tokens"], len(prompt_tokens))
            active.update(grammar=None, chunk=None, pending=None)

    model.generate, model._compute_logits = generate, compute_logits
    try:
        yield diagnostics
    finally:
        for name, previous in local_originals.items():
            if previous is absent:
                delattr(model, name)
            else:
                setattr(model, name, previous)
