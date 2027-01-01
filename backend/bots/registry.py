from __future__ import annotations

import ast
from dataclasses import dataclass
from hashlib import sha256
import importlib.util
import inspect
import os
from pathlib import Path
import textwrap
from typing import Callable

try:
    from ..constants import HAND_SIZE
    from .base import BotInformationAccess, BotPlayer
    from .greedy_bot import GreedyPlayer
    from .human_information_minimax_n_trick_bot import (
        HumanInformationMinimaxNTrickPlayer,
    )
    from .human_information_minimax_one_trick_bot import (
        HumanInformationMinimaxOneTrickPlayer,
    )
    from .legacy_human_information_minimax_n_trick_bot import (
        LegacyHumanInformationMinimaxNTrickPlayer,
    )
    from .legacy_human_information_minimax_one_trick_bot import (
        LegacyHumanInformationMinimaxOneTrickPlayer,
    )
    from .legacy_omniscient_minimax_n_trick_bot import (
        LegacyOmniscientMinimaxNTrickPlayer,
    )
    from .legacy_omniscient_minimax_one_trick_bot import (
        LegacyOmniscientMinimaxOneTrickPlayer,
    )
    from .neural_3p_bot import (
        NeuralThreePlayerBot,
        NeuralThreePlayerV1Bot,
        NeuralThreePlayerV3Bot,
        NeuralThreePlayerV4Bot,
        NeuralThreePlayerV5Bot,
    )
    from .omniscient_minimax_n_trick_bot import OmniscientMinimaxNTrickPlayer
    from .omniscient_minimax_one_trick_bot import OmniscientMinimaxOneTrickPlayer
    from .optimal_bot import OptimalBotPlayer
    from .random_bot import RandomPlayer
    from .shmir_bot import ShmirPlayer
    from .shmir_v3 import ShmirV3Player
    from .stupid_bot import StupidBot
except ImportError:
    from constants import HAND_SIZE
    from bots.base import BotInformationAccess, BotPlayer
    from bots.greedy_bot import GreedyPlayer
    from bots.human_information_minimax_n_trick_bot import (
        HumanInformationMinimaxNTrickPlayer,
    )
    from bots.human_information_minimax_one_trick_bot import (
        HumanInformationMinimaxOneTrickPlayer,
    )
    from bots.legacy_human_information_minimax_n_trick_bot import (
        LegacyHumanInformationMinimaxNTrickPlayer,
    )
    from bots.legacy_human_information_minimax_one_trick_bot import (
        LegacyHumanInformationMinimaxOneTrickPlayer,
    )
    from bots.legacy_omniscient_minimax_n_trick_bot import (
        LegacyOmniscientMinimaxNTrickPlayer,
    )
    from bots.legacy_omniscient_minimax_one_trick_bot import (
        LegacyOmniscientMinimaxOneTrickPlayer,
    )
    from bots.neural_3p_bot import (
        NeuralThreePlayerBot,
        NeuralThreePlayerV1Bot,
        NeuralThreePlayerV3Bot,
        NeuralThreePlayerV4Bot,
        NeuralThreePlayerV5Bot,
    )
    from bots.omniscient_minimax_n_trick_bot import OmniscientMinimaxNTrickPlayer
    from bots.omniscient_minimax_one_trick_bot import OmniscientMinimaxOneTrickPlayer
    from bots.optimal_bot import OptimalBotPlayer
    from bots.random_bot import RandomPlayer
    from bots.shmir_bot import ShmirPlayer
    from bots.shmir_v3 import ShmirV3Player
    from bots.stupid_bot import StupidBot


@dataclass(frozen=True)
class ReadyBotSpec:
    id: str
    label: str
    description: str
    factory: Callable[[str], BotPlayer]
    rating_fingerprint: str | None = None
    information_class: str = "fair-information"


MAX_VISIBLE_PRESET_DEPTH = 3


def _build_n_trick_specs(
    *,
    min_depth: int = 2,
    max_depth: int = HAND_SIZE,
) -> tuple[ReadyBotSpec, ...]:
    specs: list[ReadyBotSpec] = []
    for depth in range(min_depth, max_depth + 1):
        specs.append(
            ReadyBotSpec(
                id=f"{depth}-trick-minmax",
                label=f"L-{depth} Minmax",
                description=(
                    f"Searches the next {depth} completed tricks over sampled "
                    "hidden-information worlds."
                ),
                factory=lambda player_name, depth=depth: HumanInformationMinimaxNTrickPlayer(
                    player_name,
                    depth=depth,
                ),
            )
        )
        specs.append(
            ReadyBotSpec(
                id=f"o-{depth}-trick-minmax",
                label=f"Omniscient L-{depth} Minmax",
                description=(
                    f"Chooses the mathematically perfect card over the next {depth} "
                    "completed tricks."
                ),
                factory=lambda player_name, depth=depth: OmniscientMinimaxNTrickPlayer(
                    player_name,
                    depth=depth,
                ),
                information_class="omniscient",
            )
        )
    return tuple(specs)


def _build_legacy_n_trick_specs(
    *,
    min_depth: int = 2,
    max_depth: int = HAND_SIZE,
) -> tuple[ReadyBotSpec, ...]:
    specs: list[ReadyBotSpec] = []
    for depth in range(min_depth, max_depth + 1):
        specs.append(
            ReadyBotSpec(
                id=f"legacy-{depth}-trick-minmax",
                label=f"Legacy L-{depth} Minmax",
                description=(
                    f"Legacy sampled hidden-information minimax over the next "
                    f"{depth} completed tricks."
                ),
                factory=lambda player_name, depth=depth: LegacyHumanInformationMinimaxNTrickPlayer(
                    player_name,
                    depth=depth,
                ),
            )
        )
        specs.append(
            ReadyBotSpec(
                id=f"legacy-o-{depth}-trick-minmax",
                label=f"Legacy Omniscient L-{depth} Minmax",
                description=(
                    f"Legacy perfect-information minimax over the next {depth} "
                    "completed tricks."
                ),
                factory=lambda player_name, depth=depth: LegacyOmniscientMinimaxNTrickPlayer(
                    player_name,
                    depth=depth,
                ),
                information_class="omniscient",
            )
        )
    return tuple(specs)


READY_BOTS: tuple[ReadyBotSpec, ...] = (
    ReadyBotSpec(
        id="random",
        label="Random",
        description="Chooses uniformly from the legal auction and card actions returned by the backend.",
        factory=lambda player_name: RandomPlayer(player_name),
    ),
    ReadyBotSpec(
        id="greedy",
        label="Greedy",
        description="Uses a basic algorithm to choose auction and trick actions.",
        factory=lambda player_name: GreedyPlayer(player_name),
    ),
    ReadyBotSpec(
        id="stupid",
        label="Stupid",
        description="Auctions very stupidly; always bids one higher than the previous highest bid. Hard when you're about to go out.",
        factory=lambda player_name: StupidBot(player_name),
    ),
    ReadyBotSpec(
        id="shmir",
        label="Shmir",
        description=(
            "Simulates the remaining auction and all six tricks using public "
            "bids, observed voids, team scores and sampled hands."
        ),
        factory=lambda player_name: ShmirPlayer(player_name),
    ),
    ReadyBotSpec(
        id="optimal-bot",
        label="Optimal Bot",
        description=(
            "Adaptive sampled hidden-information minimax that uses the stronger "
            "depth-2 profile in three-player games and the depth-3 baseline in "
            "larger games."
        ),
        factory=lambda player_name: OptimalBotPlayer(player_name),
        rating_fingerprint="optimal-bot:v2",
    ),
    ReadyBotSpec(
        id="neural-3p-v1",
        label="Neural 3P v1",
        description=(
            "A tiny dependency-free neural policy for three-player singleton "
            "smear, with greedy fallback outside that format."
        ),
        factory=lambda player_name: NeuralThreePlayerV1Bot(
            player_name,
            model_path=NeuralThreePlayerBot.MODEL_FILE_V1,
        ),
        rating_fingerprint="neural-3p-v1:v1",
    ),
    ReadyBotSpec(
        id="neural-3p-v2",
        label="Neural 3P v2",
        description=(
            "A dependency-free 3-player singleton neural bot with mixed-teacher "
            "distillation, DAgger relabeling, and a value-guided one-ply lookahead."
        ),
        factory=lambda player_name: NeuralThreePlayerBot(
            player_name,
            model_path=NeuralThreePlayerBot.MODEL_FILE_V2,
        ),
        rating_fingerprint="neural-3p-v2:v1",
    ),
    ReadyBotSpec(
        id="neural-3p-v3",
        label="Neural 3P v3",
        description=(
            "A dependency-free 3-player singleton neural bot trained from v2 by "
            "advantage-weighted self-play and promoted head-to-head."
        ),
        factory=lambda player_name: NeuralThreePlayerV3Bot(
            player_name,
            model_path=NeuralThreePlayerBot.MODEL_FILE_V3,
        ),
        rating_fingerprint="neural-3p-v3:v1",
    ),
    ReadyBotSpec(
        id="neural-3p-v4",
        label="Neural 3P v4",
        description=(
            "A dependency-free 3-player singleton neural bot that alternates "
            "teacher-guided imitation refreshes with promoted self-play."
        ),
        factory=lambda player_name: NeuralThreePlayerV4Bot(
            player_name,
            model_path=NeuralThreePlayerBot.MODEL_FILE_V4,
        ),
        rating_fingerprint="neural-3p-v4:v2",
    ),
    ReadyBotSpec(
        id="neural-3p-v5",
        label="Neural 3P v5",
        description=(
            "A dependency-free 3-player singleton neural bot trained by offline "
            "policy improvement over fixed actor rollouts and teacher-scored states."
        ),
        factory=lambda player_name: NeuralThreePlayerV5Bot(
            player_name,
            model_path=NeuralThreePlayerBot.MODEL_FILE_V5,
        ),
        rating_fingerprint="neural-3p-v5:v1",
    ),
    ReadyBotSpec(
        id="1-trick-minmax",
        label="L-1 Minmax",
        description="Searches the current trick over sampled hidden-information worlds.",
        factory=lambda player_name: HumanInformationMinimaxOneTrickPlayer(
            player_name
        ),
    ),
    ReadyBotSpec(
        id="o-one-trick-minmax",
        label="Omniscient L-1 Minmax",
        description="Chooses the mathematically perfect card for this current trick.",
        factory=lambda player_name: OmniscientMinimaxOneTrickPlayer(
            player_name),
        information_class="omniscient",
    ),
    *_build_n_trick_specs(max_depth=MAX_VISIBLE_PRESET_DEPTH),
)

HIDDEN_BOTS: tuple[ReadyBotSpec, ...] = (
    ReadyBotSpec(
        id="shmir-v3",
        label="Shmir V3",
        description="Experimental neural hand inference, match outlook and partnership search.",
        factory=lambda player_name: ShmirV3Player(player_name),
    ),
    ReadyBotSpec(
        id="one-trick-minmax",
        label="L-1 Minmax",
        description="Alias for the default one-trick sampled hidden-information minimax bot.",
        factory=lambda player_name: HumanInformationMinimaxOneTrickPlayer(
            player_name
        ),
    ),
    ReadyBotSpec(
        id="legacy-one-trick-minmax",
        label="Legacy L-1 Minmax",
        description="Legacy one-trick sampled hidden-information minimax.",
        factory=lambda player_name: LegacyHumanInformationMinimaxOneTrickPlayer(
            player_name
        ),
    ),
    ReadyBotSpec(
        id="legacy-o-one-trick-minmax",
        label="Legacy Omniscient L-1 Minmax",
        description="Legacy one-trick perfect-information minimax.",
        factory=lambda player_name: LegacyOmniscientMinimaxOneTrickPlayer(
            player_name
        ),
        information_class="omniscient",
    ),
    *_build_n_trick_specs(min_depth=MAX_VISIBLE_PRESET_DEPTH + 1),
    *_build_legacy_n_trick_specs(),
)

READY_BOT_MAP = {bot.id: bot for bot in (*READY_BOTS, *HIDDEN_BOTS)}
BOT_FINGERPRINT_VERSION = 1
_BACKEND_ROOT = Path(__file__).resolve().parents[1]
_REPOSITORY_ROOT = _BACKEND_ROOT.parent


def get_ready_bot_spec(bot_id: str) -> ReadyBotSpec:
    try:
        return READY_BOT_MAP[bot_id]
    except KeyError as exc:
        raise ValueError(f"unknown bot id: {bot_id}") from exc


def _module_source_path(module_name: str) -> Path | None:
    if module_name.startswith("backend."):
        relative_parts = module_name.split(".")
    elif module_name.startswith("bots."):
        relative_parts = ["backend", *module_name.split(".")]
    elif module_name in {
        "card_utils",
        "constants",
        "engine",
        "gameplay",
        "models",
    }:
        relative_parts = ["backend", module_name]
    else:
        return None
    module_path = _REPOSITORY_ROOT.joinpath(*relative_parts).with_suffix(".py")
    if module_path.is_file():
        return module_path

    package_path = _REPOSITORY_ROOT.joinpath(*relative_parts, "__init__.py")
    if package_path.is_file():
        return package_path
    return None


def _resolve_imported_module_names(
    module_name: str,
    source_path: Path,
) -> set[str]:
    try:
        tree = ast.parse(source_path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError, UnicodeError):
        return set()

    imported_module_names: set[str] = set()
    package_name = module_name.rpartition(".")[0]
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_module_names.update(alias.name for alias in node.names)
            continue
        if not isinstance(node, ast.ImportFrom):
            continue

        imported_name = node.module or ""
        if node.level:
            relative_name = ("." * node.level) + imported_name
            try:
                imported_name = importlib.util.resolve_name(
                    relative_name,
                    package_name,
                )
            except (ImportError, ValueError):
                continue
        if imported_name:
            imported_module_names.add(imported_name)
    return imported_module_names


def _collect_local_source_dependencies(
    root_module_names: set[str],
) -> tuple[Path, ...]:
    pending_module_names = list(root_module_names)
    visited_module_names: set[str] = set()
    source_paths: set[Path] = set()

    while pending_module_names:
        module_name = pending_module_names.pop()
        if module_name in visited_module_names:
            continue
        visited_module_names.add(module_name)
        if module_name in {
            __name__,
            "backend.bots.registry",
            "bots.registry",
        }:
            # The registry imports every available bot. Its selected factory is
            # fingerprinted separately, so traversing it here would make an
            # unrelated bot change invalidate every rating.
            continue

        source_path = _module_source_path(module_name)
        if source_path is None:
            continue
        source_paths.add(source_path)
        pending_module_names.extend(
            imported_module_name
            for imported_module_name in _resolve_imported_module_names(
                module_name,
                source_path,
            )
            if imported_module_name not in visited_module_names
        )

    return tuple(sorted(source_paths))


def _implementation_class_for_spec(spec: ReadyBotSpec) -> type[BotPlayer]:
    factory_globals = spec.factory.__globals__
    for name in spec.factory.__code__.co_names:
        candidate = factory_globals.get(name)
        if (
            isinstance(candidate, type)
            and issubclass(candidate, BotPlayer)
            and candidate is not BotPlayer
        ):
            return candidate
    raise ValueError(f"cannot determine implementation class for bot: {spec.id}")


def _model_paths_for_spec(spec: ReadyBotSpec) -> tuple[Path, ...]:
    factory_globals = spec.factory.__globals__
    model_paths: set[Path] = set()
    referenced_classes: list[type] = []
    implementation_class = _implementation_class_for_spec(spec)
    for owner_name in spec.factory.__code__.co_names:
        owner = factory_globals.get(owner_name)
        if not isinstance(owner, type):
            continue
        referenced_classes.append(owner)
        for attribute_name in spec.factory.__code__.co_names:
            if "MODEL_FILE" not in attribute_name:
                continue
            candidate = getattr(owner, attribute_name, None)
            if isinstance(candidate, Path):
                model_paths.add(candidate)

    # Some factories select a model with a compact version token instead of a
    # direct MODEL_FILE_VN reference. Resolve that convention without loading
    # the (potentially large) model bundle.
    if not model_paths:
        version_tokens = {
            constant.upper()
            for constant in spec.factory.__code__.co_consts
            if (
                isinstance(constant, str)
                and len(constant) > 1
                and constant[0].lower() == "v"
                and constant[1:].isdigit()
            )
        }
        for owner in referenced_classes:
            for version_token in version_tokens:
                candidate = getattr(
                    owner,
                    f"MODEL_FILE_{version_token}",
                    None,
                )
                if isinstance(candidate, Path):
                    model_paths.add(candidate)

    if not model_paths:
        default_model_path = getattr(
            implementation_class,
            "MODEL_FILE",
            None,
        )
        if isinstance(default_model_path, Path):
            model_paths.add(default_model_path)

    # Fall back to every declared model artifact. This is intentionally
    # conservative: a model change may reset sibling neural ratings, but an
    # active model can never change without invalidating its stale rating.
    if not model_paths:
        for owner in referenced_classes:
            for attribute_name in dir(owner):
                if not attribute_name.startswith("MODEL_FILE_"):
                    continue
                candidate = getattr(owner, attribute_name, None)
                if isinstance(candidate, Path):
                    model_paths.add(candidate)

    for model_path in tuple(model_paths):
        if model_path.exists():
            continue
        fallback_path = getattr(implementation_class, "FALLBACK_MODEL_FILE", None)
        if isinstance(fallback_path, Path):
            model_paths.add(fallback_path)
    return tuple(sorted(model_paths))


def _fingerprint_paths_for_spec(
    spec: ReadyBotSpec,
) -> tuple[tuple[Path, ...], tuple[Path, ...]]:
    implementation_class = _implementation_class_for_spec(spec)
    root_module_names = {
        cls.__module__
        for cls in implementation_class.__mro__
        if isinstance(cls, type) and issubclass(cls, BotPlayer)
    }
    return (
        _collect_local_source_dependencies(root_module_names),
        _model_paths_for_spec(spec),
    )


def _factory_fingerprint_text(factory: Callable[[str], BotPlayer]) -> str:
    try:
        factory_source = textwrap.dedent(inspect.getsource(factory)).strip()
    except (OSError, TypeError):
        factory_source = factory.__code__.co_code.hex()
    closure_values = tuple(
        repr(cell.cell_contents)
        for cell in (factory.__closure__ or ())
    )
    return repr(
        (
            factory_source,
            factory.__defaults__,
            factory.__kwdefaults__,
            closure_values,
        )
    )


def _update_fingerprint_with_file(
    digest,
    *,
    kind: str,
    path: Path,
) -> None:
    resolved_path = path.resolve()
    try:
        display_path = resolved_path.relative_to(_REPOSITORY_ROOT).as_posix()
    except ValueError:
        display_path = resolved_path.name
    digest.update(kind.encode("utf-8"))
    digest.update(b"\0")
    digest.update(display_path.encode("utf-8"))
    digest.update(b"\0")
    try:
        digest.update(resolved_path.read_bytes())
    except FileNotFoundError:
        digest.update(b"<missing>")
    digest.update(b"\0")


def get_ready_bot_rating_fingerprint(bot_id: str) -> str:
    spec = get_ready_bot_spec(bot_id)
    source_paths, model_paths = _fingerprint_paths_for_spec(spec)
    digest = sha256()
    digest.update(f"smear-bot-fingerprint-v{BOT_FINGERPRINT_VERSION}".encode("utf-8"))
    digest.update(b"\0")
    digest.update(spec.id.encode("utf-8"))
    digest.update(b"\0")
    digest.update((spec.rating_fingerprint or "").encode("utf-8"))
    digest.update(b"\0")
    digest.update(_factory_fingerprint_text(spec.factory).encode("utf-8"))
    digest.update(b"\0")
    for source_path in source_paths:
        _update_fingerprint_with_file(
            digest,
            kind="source",
            path=source_path,
        )
    for model_path in model_paths:
        _update_fingerprint_with_file(
            digest,
            kind="model",
            path=model_path,
        )
    fingerprint_prefix = spec.rating_fingerprint or spec.id
    return f"{fingerprint_prefix}:sha256:{digest.hexdigest()}"


def build_ready_bot(bot_id: str, player_name: str) -> BotPlayer:
    spec = get_ready_bot_spec(bot_id)
    bot = spec.factory(player_name)
    if not isinstance(bot.information_access, BotInformationAccess):
        raise ValueError(
            f"bot '{bot_id}' must declare BotInformationAccess metadata"
        )
    if bot.information_access.value != spec.information_class:
        raise ValueError(
            f"bot '{bot_id}' registry information class "
            f"'{spec.information_class}' does not match implementation "
            f"'{bot.information_access.value}'"
        )
    return bot


def list_ready_bot_metadata() -> list[dict[str, str]]:
    presets = READY_BOTS
    if os.getenv("SMEAR_EXPERIMENTAL_SHMIR") == "1":
        presets = (*presets, get_ready_bot_spec("shmir-v3"))
    return [
        {
            "id": bot.id,
            "label": bot.label,
            "description": bot.description,
            "information_class": bot.information_class,
        }
        for bot in presets
    ]
