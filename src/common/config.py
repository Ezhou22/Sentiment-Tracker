"""Config loading utilities.

All pipeline parameters live in config/*.yaml. This module loads them once
and exposes typed accessors. Hardcoded parameters anywhere else in the
codebase is a bug.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "config"
DATA_DIR = PROJECT_ROOT / "data"


@dataclass(frozen=True)
class UniverseConfig:
    market_cap_threshold_usd: float | None
    start_year: int
    end_year: int
    form_types: list[str]
    excluded_sic_ranges: list[tuple[int, int]]
    company_tickers_url: str
    company_facts_base: str
    edgar_archives_base: str
    user_agent: str
    requests_per_second: int

    @classmethod
    def load(cls, path: Path | None = None) -> "UniverseConfig":
        path = path or CONFIG_DIR / "universe.yaml"
        with open(path) as f:
            raw = yaml.safe_load(f)

        user_agent_env = raw.get("user_agent_env", "SEC_USER_AGENT")
        user_agent = os.environ.get(user_agent_env)
        if not user_agent:
            raise RuntimeError(
                f"SEC requires a user agent. Set env var {user_agent_env} "
                f"to 'Your Name your.email@domain.com' before running."
            )

        mcap_raw = raw["universe"].get("market_cap_threshold_usd")
        mcap = float(mcap_raw) if mcap_raw is not None else None

        return cls(
            market_cap_threshold_usd=mcap,
            start_year=int(raw["universe"]["start_year"]),
            end_year=int(raw["universe"]["end_year"]),
            form_types=list(raw["universe"]["form_types"]),
            excluded_sic_ranges=[tuple(r) for r in raw["universe"]["excluded_sic_ranges"]],
            company_tickers_url=raw["sources"]["company_tickers_url"],
            company_facts_base=raw["sources"]["company_facts_base"],
            edgar_archives_base=raw["sources"]["edgar_archives_base"],
            user_agent=user_agent,
            requests_per_second=int(raw["requests_per_second"]),
        )


@dataclass(frozen=True)
class SectionSpec:
    name: str
    display_name: str
    header_patterns: list[str]
    end_patterns: list[str]
    min_word_count: int


def load_section_specs(path: Path | None = None) -> list[SectionSpec]:
    path = path or CONFIG_DIR / "sections.yaml"
    with open(path) as f:
        raw = yaml.safe_load(f)
    return [SectionSpec(**s) for s in raw["sections"]]


def load_universe_form_types(path: Path | None = None) -> list[str]:
    """Load configured filing form types without requiring SEC credentials."""
    path = path or CONFIG_DIR / "universe.yaml"
    with open(path) as f:
        raw = yaml.safe_load(f)
    return list(raw["universe"]["form_types"])
