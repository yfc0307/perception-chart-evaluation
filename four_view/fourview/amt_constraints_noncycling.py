"""Prospective fallback candidate: omit control-state cycles with no music output.

This module is NOT part of the frozen v2 recovery policy. It must be selected and
fingerprinted explicitly before use. No logits, token values, note times, or
forced prompts are rewritten; only an additional legality mask is applied.

The factory override is process-local and requires a single generation worker.
Do not run another constrained-generation context concurrently in this process.
"""
from __future__ import annotations

from contextlib import contextmanager

from . import amt_constraints as base


POLICY_ID = "muscriptor_constrained_greedy_bounded_active_notes_noncycling_v1"
BASE_POLICY_ID = base.POLICY_ID
_active = False


class NonCyclingChunkGrammar(base.ChunkGrammar):
    """A program/velocity state can be revisited only after a musical action."""
    def __init__(self, vocab, eos_id, window_ticks=500):
        super().__init__(vocab, eos_id)
        if window_ticks != 500:
            raise ValueError("This candidate supports the pinned five-second, 100 Hz window only")
        self.window_ticks = window_ticks
        self.control_states = {(self.program, self.velocity)}
        self.open_notes = set()

    def reason(self, token):
        reason = super().reason(token)
        if reason is not None:
            return reason
        event = self.vocab[int(token)]
        if not self.prologue:
            if event.type == "shift" and event.value >= self.window_ticks:
                return "shift_outside_chunk"
            if (event.type == "pitch" and self.velocity == 0
                    and (self.program, event.value) not in self.open_notes):
                return "note_off_without_open_note"
        if event.type == "program":
            target = (event.value, self.velocity)
        elif event.type == "velocity":
            target = (self.program, event.value)
        else:
            return None
        return "control_state_cycle" if target in self.control_states else None

    def allowed(self):
        result = super().allowed()
        if not self.prologue:
            shifts = self.indices.get("shift", [])
            result[shifts] &= self.values[shifts] < self.window_ticks
            if self.program is not None and self.velocity == 0:
                for token in self.indices.get("pitch", []):
                    if (self.program, int(self.values[token])) not in self.open_notes:
                        result[token] = False
        for program, velocity in self.control_states:
            if program is not None and velocity == self.velocity:
                result[self.lookup[("program", program)]] = False
            if not self.prologue and velocity is not None and program == self.program:
                result[self.lookup[("velocity", velocity)]] = False
        return result

    def observe(self, token):
        event = self.vocab[int(token)]
        was_prologue, previous_tick = self.prologue, self.tick
        previous_program, previous_velocity = self.program, self.velocity
        key = (previous_program, event.value)
        was_open = key in self.open_notes
        was_tied = key in self.tie_notes
        in_window = 0 <= previous_tick < self.window_ticks
        super().observe(token)
        state = (self.program, self.velocity)
        if event.type in ("program", "velocity"):
            self.control_states.add(state)
            return
        # Tie declarations carry the upstream tracker's open set into a chunk.
        if event.type == "tie" and was_prologue:
            self.open_notes = set(self.tie_notes)
        elif (event.type == "pitch" and not was_prologue and in_window
              and previous_program is not None and previous_velocity is not None):
            if previous_velocity > 0:
                self.open_notes.add(key)
            else:
                self.open_notes.discard(key)
        # Out-of-window pitches and offsets of inactive notes produce no note
        # action in the decoder and must not reset the control-cycle guard.
        meaningful = (
            (event.type == "pitch" and previous_program is not None
             and ((was_prologue and not was_tied)
                  or (not was_prologue and in_window and previous_velocity is not None
                      and (previous_velocity > 0 or was_open))))
            or (event.type == "drum" and not was_prologue and in_window)
            or (event.type == "tie" and was_prologue)
            or (event.type == "shift" and not was_prologue and previous_tick < event.value < self.window_ticks)
        )
        if meaningful:
            self.control_states = {state}


@contextmanager
def constrained_generation(transcriber):
    """Use the candidate only inside this single-worker scope, then restore it."""
    global _active
    if _active:
        raise RuntimeError("Concurrent or nested noncycling generation is unsupported")
    if transcriber._tokenizer.frame_rate != 100:
        raise ValueError("This candidate requires the pinned 100 Hz token frame rate")
    _active = True
    original_factory = base.ChunkGrammar
    base.ChunkGrammar = NonCyclingChunkGrammar
    try:
        with base.constrained_generation(transcriber) as diagnostics:
            diagnostics["policy"] = POLICY_ID
            diagnostics["base_policy"] = BASE_POLICY_ID
            diagnostics["control_cycle_rule"] = "forbid revisiting program_velocity state until a pitch, drum, tie, or increasing shift action"
            diagnostics["shift_bounds"] = {"minimum_exclusive": 0, "maximum_exclusive": 500,
                                             "window_seconds": 5, "token_frame_rate": 100}
            diagnostics["note_off_rule"] = "require a note open from the tie prologue or a prior in-window note-on"
            yield diagnostics
    finally:
        base.ChunkGrammar = original_factory
        _active = False
