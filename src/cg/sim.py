"""
Low-Level Ctypes Binding for Native PTCG C++ Engine
"""

import ctypes
import os
import platform


class StartData(ctypes.Structure):
    _fields_ = [
        ("battlePtr", ctypes.c_void_p),
        ("errorPlayer", ctypes.c_int),
        ("errorType", ctypes.c_int),
    ]


class SerialData(ctypes.Structure):
    _fields_ = [
        ("json", ctypes.c_char_p),
        ("data", ctypes.POINTER(ctypes.c_ubyte)),
        ("count", ctypes.c_int),
        ("selectPlayer", ctypes.c_int),
    ]


class V6ObservationBuffer(ctypes.Structure):
    _fields_ = [
        ("entity_ids", ctypes.c_int * 12),
        ("entity_features", ctypes.c_float * (12 * 36)),
        ("entity_tool_ids", ctypes.c_int * 12),
        ("entity_pre_evolution_ids", ctypes.c_int * (12 * 3)),
        ("entity_energy_card_ids", ctypes.c_int * (12 * 8)),
        ("hand_ids", ctypes.c_int * 24),
        ("discard_ids", ctypes.c_int * (2 * 30)),
        ("revealed_ids", ctypes.c_int * 120),
        ("prize_ids", ctypes.c_int * (2 * 6)),
        ("search_ids", ctypes.c_int * 60),
        ("looking_ids", ctypes.c_int * 60),
        ("own_deck_ids", ctypes.c_int * 60),
        ("context_card_ids", ctypes.c_int * 3),
        ("log_card_ids", ctypes.c_int * 10),
        ("option_card_ids", ctypes.c_int * 65),
        ("option_attack_ids", ctypes.c_int * 65),
        ("option_types", ctypes.c_int * 65),
        ("option_areas", ctypes.c_int * 65),
        ("option_features", ctypes.c_float * (65 * 21)),
        ("vector", ctypes.c_float * 1500),
        ("aux_target", ctypes.c_float * 2000),
        ("aux_own_deck_ids", ctypes.c_int * 60),
        ("aux_own_prize_ids", ctypes.c_int * 6),
        ("aux_opponent_hand_ids", ctypes.c_int * 24),
        ("aux_opponent_deck_ids", ctypes.c_int * 60),
        ("aux_opponent_prize_ids", ctypes.c_int * 6),
        ("action_mask", ctypes.c_int8 * 66),
    ]


# Load native dynamic library
os_name = platform.system()
cg_dir = os.path.dirname(os.path.abspath(__file__))

if os_name == "Windows":
    lib_path = os.path.join(cg_dir, "cg.dll")
elif os_name == "Darwin":
    lib_path = os.path.join(cg_dir, "libcg.dylib")
elif platform.machine() in ("arm64", "aarch64"):
    lib_path = os.path.join(cg_dir, "libcg-arm64.so")
else:
    lib_path = os.path.join(cg_dir, "libcg.so")

if not os.path.exists(lib_path):
    raise FileNotFoundError(f"Native PTCG engine library not found at: {lib_path}")

lib = ctypes.cdll.LoadLibrary(lib_path)

# Declare function signatures
lib.GameInitialize()

lib.BattleStart.restype = StartData
lib.BattleStart.argtypes = [ctypes.POINTER(ctypes.c_int)]

lib.BattleFinish.argtypes = [ctypes.c_void_p]

lib.GetBattleData.restype = SerialData
lib.GetBattleData.argtypes = [ctypes.c_void_p]

lib.Select.restype = ctypes.c_int
lib.Select.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int]

try:
    lib.GetV6Observation.restype = ctypes.c_int
    lib.GetV6Observation.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.POINTER(V6ObservationBuffer),
    ]
    HAS_NATIVE_V6_OBSERVATION = True
except AttributeError:
    HAS_NATIVE_V6_OBSERVATION = False


class Battle:
    """Thread-safe or instance wrapper for battle pointer."""
    def __init__(self, battle_ptr=None):
        self.battle_ptr = battle_ptr


def start_battle(deck0: list[int], deck1: list[int]) -> ctypes.c_void_p:
    """Starts a battle with 2 60-card decks and returns the battle pointer."""
    if len(deck0) != 60 or len(deck1) != 60:
        raise ValueError(f"Decks must contain exactly 60 cards each (got {len(deck0)} and {len(deck1)})")

    cards = deck0 + deck1
    arg = (ctypes.c_int * len(cards))(*cards)
    start_data = lib.BattleStart(arg)
    if not start_data.battlePtr:
        raise RuntimeError(f"BattleStart failed: errorPlayer={start_data.errorPlayer}, errorType={start_data.errorType}")
    return start_data.battlePtr


def finish_battle(battle_ptr: ctypes.c_void_p):
    """Frees native battle memory."""
    if battle_ptr:
        lib.BattleFinish(battle_ptr)


def select_option(battle_ptr: ctypes.c_void_p, select_list: list[int]) -> int:
    """Submits an action selection list to the engine."""
    arg = (ctypes.c_int * len(select_list))(*select_list)
    err = lib.Select(battle_ptr, arg, len(select_list))
    return err


def get_v6_observation(battle_ptr: ctypes.c_void_p, perspective: int, buffer: V6ObservationBuffer) -> int:
    """Populates a V6ObservationBuffer directly from native C++ memory."""
    err = lib.GetV6Observation(battle_ptr, perspective, None, 0, ctypes.byref(buffer))
    return err

def get_select_player(battle_ptr: ctypes.c_void_p) -> int:
    """Gets the player index who needs to select an action."""
    serial_data = lib.GetBattleData(battle_ptr)
    return serial_data.selectPlayer
