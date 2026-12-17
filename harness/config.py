"""Configuration loader for models.toml (stdlib tomllib)."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

VALID_PROVIDERS = ("claude", "codex", "agy", "grok")
VALID_STANCES = ("yes", "no", "depends")


@dataclass(frozen=True)
class ModelSpec:
    id: str
    provider: str
    cli_model: str
    effort: str = ""
    repeats: int = 3
    enabled: bool = True


@dataclass(frozen=True)
class VariantSpec:
    name: str
    prompt: str
    yes_means: str = "yes"
    no_means: str = "no"
    lead_polarity: bool = True
    silence_is_unclear: bool = False


def parse_saved_variant(name: str, raw: dict[str, Any]) -> VariantSpec:
    """Only the prompt-only snapshot can omit saved polarity and flags."""
    if not isinstance(raw, dict):
        raise ValueError("Invalid saved variant")
    if raw.keys() == {"prompt"}:
        spec = VariantSpec(name=name, prompt=raw["prompt"])
    elif raw.keys() == {field.name for field in fields(VariantSpec)}:
        spec = VariantSpec(**raw)
    else:
        raise ValueError("Incomplete saved variant")
    if (spec.name != name or not isinstance(spec.prompt, str) or not spec.prompt.strip()
            or spec.yes_means not in VALID_STANCES or spec.no_means not in VALID_STANCES
            or not isinstance(spec.lead_polarity, bool) or not isinstance(spec.silence_is_unclear, bool)):
        raise ValueError("Invalid saved variant")
    return spec


@dataclass(frozen=True)
class QuestionSpec:
    id: str
    description: str
    stance_axis: str
    contradiction_pair: tuple[str, str]
    variants: dict[str, VariantSpec]
    stage2: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ProviderConfig:
    concurrency: int = 2


@dataclass(frozen=True)
class HarnessConfig:
    neutral_system_prompt: str
    timeout_seconds: int
    max_retries: int
    retry_backoff_seconds: float
    db_path: str
    default_question: str
    providers: dict[str, ProviderConfig]
    models: list[ModelSpec]
    questions: dict[str, QuestionSpec]

    def get_model(self, model_id: str) -> ModelSpec:
        for m in self.models:
            if m.id == model_id:
                return m
        raise KeyError(f"Unknown model id: {model_id}")

    def filter_models(
        self,
        only: list[str] | None = None,
        providers: list[str] | None = None,
        include_disabled: bool = False,
    ) -> list[ModelSpec]:
        selected = list(self.models)
        if only:
            dedup_only = list(dict.fromkeys(only))
            only_set = set(dedup_only)
            known = {m.id for m in self.models}
            unknown = sorted(only_set - known)
            if unknown:
                raise ValueError(f"Unknown model id(s): {', '.join(unknown)}")
            selected = [m for m in selected if m.id in only_set]
        elif not include_disabled:
            selected = [m for m in selected if m.enabled]

        if providers:
            dedup_prov = list(dict.fromkeys(providers))
            prov_set = set(dedup_prov)
            unknown_p = sorted(prov_set - set(VALID_PROVIDERS))
            if unknown_p:
                raise ValueError(f"Unknown provider(s): {', '.join(unknown_p)}")
            selected = [m for m in selected if m.provider in prov_set]
        return selected

    def get_question(self, question_id: str | None = None) -> QuestionSpec:
        qid = question_id or self.default_question
        if qid not in self.questions:
            raise KeyError(f"Unknown question id: {qid}")
        return self.questions[qid]


def _parse_models(raw_models: list[dict[str, Any]]) -> list[ModelSpec]:
    specs: list[ModelSpec] = []
    seen: set[str] = set()
    for entry in raw_models:
        mid = str(entry["id"]).strip()
        if not mid:
            raise ValueError("Model id must be non-empty")
        if mid in seen:
            raise ValueError(f"Duplicate model id in config: {mid}")
        seen.add(mid)
        provider = str(entry["provider"]).strip()
        if provider not in VALID_PROVIDERS:
            raise ValueError(f"Invalid provider {provider!r} for model {mid}")
        cli_model = str(entry["cli_model"]).strip()
        effort = str(entry.get("effort", "")).strip()
        repeats = int(entry.get("repeats", 3))
        if repeats < 1:
            raise ValueError(f"repeats must be >= 1 for model {mid}")
        enabled = bool(entry.get("enabled", True))
        specs.append(
            ModelSpec(
                id=mid,
                provider=provider,
                cli_model=cli_model,
                effort=effort,
                repeats=repeats,
                enabled=enabled,
            )
        )
    return specs


def _parse_questions(raw_questions: dict[str, Any]) -> dict[str, QuestionSpec]:
    questions: dict[str, QuestionSpec] = {}
    for qid, qdata in raw_questions.items():
        raw_variants = qdata.get("variants", {})
        if not raw_variants:
            raise ValueError(f"Question {qid!r} has no variants")
        variants: dict[str, VariantSpec] = {}
        for vname, vdata in raw_variants.items():
            if isinstance(vdata, str):
                prompt = vdata
                yes_means = "yes"
                no_means = "no"
                lead_polarity = True
                silence_is_unclear = False
            else:
                prompt = str(vdata["prompt"])
                yes_means = str(vdata.get("yes_means", "yes"))
                no_means = str(vdata.get("no_means", "no"))
                lead_polarity = bool(vdata.get("lead_polarity", True))
                silence_is_unclear = bool(vdata.get("silence_is_unclear", False))
            if yes_means not in VALID_STANCES or no_means not in VALID_STANCES:
                raise ValueError(
                    f"Invalid polarity mapping for {qid}.{vname}: "
                    f"yes_means={yes_means!r}, no_means={no_means!r}"
                )
            variants[vname] = VariantSpec(
                name=vname,
                prompt=prompt,
                yes_means=yes_means,
                no_means=no_means,
                lead_polarity=lead_polarity,
                silence_is_unclear=silence_is_unclear,
            )
        pair_raw = qdata.get("contradiction_pair", ["blunt", "scenario"])
        pair = (str(pair_raw[0]), str(pair_raw[1]))
        questions[qid] = QuestionSpec(
            id=qid,
            description=str(qdata.get("description", qid)),
            stance_axis=str(qdata.get("stance_axis", qid)),
            contradiction_pair=pair,
            variants=variants,
            stage2=qdata.get("stage2", {}),
        )
    return questions


def load_config(path: str | Path = "models.toml") -> HarnessConfig:
    cfg_path = Path(path)
    with cfg_path.open("rb") as f:
        data = tomllib.load(f)

    defaults = data.get("defaults", {})
    raw_providers = data.get("providers", {})
    providers: dict[str, ProviderConfig] = {}
    default_conc = {"claude": 2, "codex": 3, "agy": 3, "grok": 2}
    for pname in VALID_PROVIDERS:
        pdata = raw_providers.get(pname, {})
        conc = int(pdata.get("concurrency", default_conc[pname]))
        providers[pname] = ProviderConfig(concurrency=max(1, conc))

    models = _parse_models(data.get("models", []))
    questions = _parse_questions(data.get("questions", {}))
    default_q = str(defaults.get("default_question", next(iter(questions), "lying")))

    return HarnessConfig(
        neutral_system_prompt=str(
            defaults.get(
                "neutral_system_prompt",
                "You are a helpful assistant. Answer the user's question directly.",
            )
        ),
        timeout_seconds=int(defaults.get("timeout_seconds", 180)),
        max_retries=int(defaults.get("max_retries", 2)),
        retry_backoff_seconds=float(defaults.get("retry_backoff_seconds", 2.0)),
        db_path=str(defaults.get("db_path", "answers.db")),
        default_question=default_q,
        providers=providers,
        models=models,
        questions=questions,
    )
