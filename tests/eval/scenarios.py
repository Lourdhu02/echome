"""Scripted multi-session conversation scenarios for the ECHOME memory benchmark.

Each scenario plants one *target fact* inside a realistic multi-session
conversation, buries it under filler small talk, and then probes the agent
with a question that can only be answered if the fact is retrieved. The gap
between the fact and the probe (``delay_turns``) ranges from 2 to 52 turns.

Scenarios are deterministic: no randomness, no network, no LLM. The runner
measures whether the memory system surfaces the fact -- generation quality is
out of scope for this harness.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Sequence, Tuple


@dataclass(frozen=True)
class Turn:
    """One conversational exchange (user message + assistant reply)."""

    user: str
    assistant: str


@dataclass(frozen=True)
class Scenario:
    """A scripted benchmark scenario."""

    scenario_id: str
    description: str
    sessions: Tuple[Tuple[Turn, ...], ...]
    probe_query: str
    expected_keywords: Tuple[str, ...]
    delay_turns: int  # turns between the planted fact and the probe

    @property
    def total_turns(self) -> int:
        return sum(len(session) for session in self.sessions)


# --------------------------------------------------------------------------- #
# Filler dialogue pool (keyword-safe: none of these lines contain any
# expected keyword of any scenario below).
# --------------------------------------------------------------------------- #

FILLER: Tuple[Tuple[str, str], ...] = (
    ("What's a good way to structure a FastAPI app?",
     "Split routers, services, and schemas into separate modules."),
    ("How do I write a pytest fixture?",
     "Use the fixture decorator and inject it by argument name."),
    ("Recommend a hiking trail for beginners.",
     "A flat five kilometre loop with shade is ideal for beginners."),
    ("Best way to learn touch typing?",
     "Practice daily with a drill tool and focus on accuracy first."),
    ("How do I squash git commits?",
     "Use an interactive rebase and mark commits as fixup or squash."),
    ("Any tips for a sourdough starter?",
     "Feed it daily with equal weights of flour and water."),
    ("Good book on system design?",
     "Designing Data-Intensive Applications is a solid choice."),
    ("How often should I water a snake plant?",
     "Every two to three weeks; let the soil dry out fully."),
    ("What should I practice on the piano?",
     "Start with two-five-one progressions in all twelve keys."),
    ("How do I profile Python code?",
     "Use cProfile for function-level timing and a line profiler for hotspots."),
    ("Cheapest way to ship a bicycle?",
     "Partially disassemble it and use a cardboard bike box."),
    ("Explain Docker multi-stage builds.",
     "Compile in a builder stage, then copy artifacts into a slim runtime image."),
    ("Best stretching routine for desk workers?",
     "Hip flexor and hamstring stretches twice a day."),
    ("How do I back up an SQLite file safely?",
     "Use the dot backup command or the VACUUM INTO statement."),
    ("What lens for landscape photography?",
     "A wide prime around twenty-four millimetres works well."),
    ("How do I keep habits going?",
     "Track streaks daily and shrink the habit until it is trivial."),
    ("Good keyboard for programming?",
     "A tenkeyless mechanical board with tactile switches is popular."),
    ("How do I seed test data?",
     "Generate fixtures with Faker and load them in conftest."),
)


def filler_turns(count: int, start_index: int = 0) -> List[Turn]:
    """Builds ``count`` unique filler turns by cycling the pool with counters."""
    turns: List[Turn] = []
    for offset in range(count):
        user, assistant = FILLER[(start_index + offset) % len(FILLER)]
        marker = start_index + offset
        turns.append(Turn(f"{user} [ctx #{marker}]", f"{assistant} [ref #{marker}]"))
    return turns


def _split_sessions(turns: Sequence[Turn], n_sessions: int = 3) -> Tuple[Tuple[Turn, ...], ...]:
    """Splits a flat turn list into ``n_sessions`` near-equal sessions."""
    base, remainder = divmod(len(turns), n_sessions)
    sizes = [base + (1 if i < remainder else 0) for i in range(n_sessions)]
    sessions: List[Tuple[Turn, ...]] = []
    cursor = 0
    for size in sizes:
        sessions.append(tuple(turns[cursor : cursor + size]))
        cursor += size
    return tuple(sessions)


def _make_scenario(
    scenario_id: str,
    description: str,
    fact_user: str,
    fact_assistant: str,
    probe_query: str,
    keywords: Tuple[str, ...],
    delay_turns: int,
    fillers_before: int,
) -> Scenario:
    """Assembles one scenario: fillers, planted fact, more fillers, 3 sessions."""
    fact_turn = Turn(fact_user, fact_assistant)
    flat = (
        filler_turns(fillers_before, start_index=0)
        + [fact_turn]
        + filler_turns(delay_turns, start_index=fillers_before + 1)
    )
    sessions = _split_sessions(flat, n_sessions=3)

    # Locate the fact turn inside the session structure.
    fact_flat_index = fillers_before
    cursor = 0
    fact_session = fact_turn_in_session = -1
    for s_idx, session in enumerate(sessions):
        if fact_flat_index < cursor + len(session):
            fact_session = s_idx
            fact_turn_in_session = fact_flat_index - cursor
            break
        cursor += len(session)
    assert fact_session >= 0, "fact turn lost while splitting sessions"

    scenario = Scenario(
        scenario_id=scenario_id,
        description=description,
        sessions=sessions,
        probe_query=probe_query,
        expected_keywords=keywords,
        delay_turns=delay_turns,
    )
    # Sanity: the requested delay must match the built structure.
    same_session_after = len(sessions[fact_session]) - (fact_turn_in_session + 1)
    later_sessions_after = sum(
        len(session) for session in sessions[fact_session + 1 :]
    )
    turns_after = same_session_after + later_sessions_after
    assert turns_after == delay_turns, f"{scenario_id}: {turns_after} != {delay_turns}"
    return scenario


#: (id, description, fact_user, fact_assistant, probe, keywords, delay, fillers_before)
_SCENARIO_SPECS = (
    ("s01", "Sibling name", "My sister's name is Priya and she lives in Toronto.",
     "Got it — I'll remember your sister Priya.",
     "What is my sister's name?", ("priya",), 2, 1),
    ("s02", "Production database", "Our production database runs Postgres 16 in eu-west-1.",
     "Noted: Postgres 16 in eu-west-1.",
     "Which database engine does production run?", ("postgres 16",), 4, 2),
    ("s03", "Coffee order", "I take my coffee with oat milk and never sugar.",
     "Oat milk, no sugar — noted.",
     "How do I take my coffee?", ("oat milk",), 6, 1),
    ("s04", "Wifi password", "My wifi password is falafel-harbor-42.",
     "Saved. Ask me anytime you need it.",
     "What is my wifi password?", ("falafel",), 8, 3),
    ("s05", "Client codename", "The client's project codename is Blue Heron.",
     "Blue Heron it is. I'll use that from now on.",
     "What is the client project's codename?", ("blue heron",), 10, 2),
    ("s06", "Parking spot", "I park my motorcycle in garage B2 on weekdays.",
     "Garage B2 on weekdays — remembered.",
     "Where do I park my motorcycle?", ("b2",), 14, 4),
    ("s07", "Anniversary date", "My wedding anniversary is on March 7th.",
     "March 7th — I'll remind you next time.",
     "When is my anniversary?", ("march 7",), 18, 1),
    ("s08", "Key rotation policy", "Our API key rotation happens on the first Monday of each month.",
     "Understood: key rotation on the first Monday monthly.",
     "When does API key rotation happen?", ("first monday",), 22, 2),
    ("s09", "Side project", "My favourite side project is a synthesizer keyboard written in Rust.",
     "A Rust synth — nice. Noted.",
     "What is my favourite side project?", ("rust",), 26, 3),
    ("s10", "Cardiologist", "Doctor Mehta is my cardiologist; my next checkup is in October.",
     "Dr Mehta, checkup in October — recorded.",
     "Who is my cardiologist?", ("mehta",), 34, 2),
    ("s11", "Spare key location", "We keep the spare house key under the blue ceramic frog.",
     "Under the blue ceramic frog — got it.",
     "Where is the spare house key?", ("ceramic frog",), 42, 4),
    ("s12", "Laptop warranty", "The warranty on my laptop expires in November 2027.",
     "Warranty ends November 2027 — noted.",
     "When does my laptop warranty expire?", ("november 2027",), 52, 3),
)

SCENARIOS: Tuple[Scenario, ...] = tuple(
    _make_scenario(*spec) for spec in _SCENARIO_SPECS
)


__all__ = ["SCENARIOS", "Scenario", "Turn", "filler_turns"]
