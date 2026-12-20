"""Feature families, pair counts and scan controls for the scoring head."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Recipe:
    arm: str
    feature: str = "rich"
    anomaly_count: int = 32
    include_scan: bool = True

    @property
    def name(self) -> str:
        scan = "scan" if self.include_scan else "no_scan"
        return f"{self.arm}__{self.feature}__count{self.anomaly_count}__{scan}"


def _recipes(arms: set[str]) -> list[Recipe]:
    result = []
    for arm in ("single_broad", "soft_broad"):
        if arm not in arms:
            continue
        result.extend(
            [
                Recipe(arm, anomaly_count=count, include_scan=include_scan)
                for count in (8, 16, 32, 64)
                for include_scan in ((True, False) if count == 32 else (True,))
            ]
        )
        result.append(Recipe(arm, feature="raw", anomaly_count=32))
    for arm in (
        "manual_broad",
        "chart_broad",
        "single_medium",
        "soft_medium",
        "po3ad_paper",
        "po3ad_official",
    ):
        if arm in arms:
            result.append(Recipe(arm))
    for arm in ("single_full_broad", "soft_full_broad"):
        if arm in arms:
            result.append(Recipe(arm))
    for arm in sorted(arms):
        result.append(Recipe(arm, feature="reliability", anomaly_count=32))
    return result


def _select_recipes(arms: set[str], recipe_names: list[str] | None = None) -> list[Recipe]:
    available = _recipes(arms)
    if not recipe_names:
        return available
    by_name = {recipe.name: recipe for recipe in available}
    unknown = set(recipe_names) - set(by_name)
    if unknown:
        raise ValueError(f"unknown evidence recipes: {sorted(unknown)}")
    return [by_name[name] for name in recipe_names]
