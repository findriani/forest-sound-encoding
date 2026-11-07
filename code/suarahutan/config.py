"""Paths and fixed study settings (Research_Protocol_RESTI.md v0.3, Compute_Workflow.md v0.4).

Paths come from environment variables so the same code runs on the laptop and on RunPod:
  SH_ROOT     working folder for chunks, features, embeddings, runs and logs
  SH_DATA     folder holding FSC22.zip and ESC-50-master.zip
  SH_RESULTS  results folder (CSV, TXT, RESULTS_NOTES.md)
  SH_FFMPEG   ffmpeg executable (default: ffmpeg on PATH)
"""
import os
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get("SH_ROOT", PROJECT / "work"))
DATA = Path(os.environ.get("SH_DATA", PROJECT.parent / "Dataset"))
RESULTS = Path(os.environ.get("SH_RESULTS", PROJECT / "results"))
FFMPEG = os.environ.get("SH_FFMPEG", "ffmpeg")
# CPUs actually allocated: a RunPod pod reports the host's cores (256 on the Stage 1 pod) but has 32
CPUS = int(os.environ.get("SH_CPUS") or os.environ.get("RUNPOD_CPU_COUNT") or os.cpu_count())

ZIPS = {"fsc22": "FSC22.zip", "esc50": "ESC-50-master.zip"}
PRECHECK = RESULTS / "00_precheck"
META = RESULTS / "01_meta"

CHUNKS = ROOT / "chunks"
FEAT = ROOT / "feat"
EMB = ROOT / "emb"
RUNS = ROOT / "runs"
LOGS = ROOT / "logs"
AUDIO = ROOT / "audio"
# Scratch files of the codec round trips: on local disk if SH_TMP is set (the pod volume is a network file system)
TMP = Path(os.environ.get("SH_TMP", ROOT / "tmp"))

# Audio
SR = 44100
SR_CLAP = 48000
CLIP_S = 5
N = SR * CLIP_S
N_CLAP = SR_CLAP * CLIP_S
CHUNK_CLIPS = 25
LOWPASS_HZ = 12000

# Log-mel for the CNN (fixed 1 Nov 2026, before caching)
N_FFT = 2048
HOP = 441
N_MELS = 128
FMIN, FMAX = 0.0, SR / 2
LOG_FLOOR = 1e-10
FRAMES = 1 + N // HOP

# Versions. "kbps" is the nominal mono payload used for storage figures.
VERSIONS = {
    "ref":           {"type": "reference", "kbps": 705.6, "label": "44.1 kHz, 16-bit (reference)"},
    "sr32k":         {"type": "sample rate", "kbps": 512.0, "rate": 32000, "label": "32 kHz, 16-bit"},
    "sr16k":         {"type": "sample rate", "kbps": 256.0, "rate": 16000, "label": "16 kHz, 16-bit"},
    "sr8k":          {"type": "sample rate", "kbps": 128.0, "rate": 8000, "label": "8 kHz, 16-bit"},
    "pcm8":          {"type": "bit depth", "kbps": 352.8, "label": "44.1 kHz, 8-bit"},
    "mp3_128":       {"type": "lossy", "kbps": 128.0, "codec": "mp3", "label": "MP3 128 kbps"},
    "mp3_64":        {"type": "lossy", "kbps": 64.0, "codec": "mp3", "label": "MP3 64 kbps"},
    "mp3_32":        {"type": "lossy", "kbps": 32.0, "codec": "mp3", "label": "MP3 32 kbps"},
    "opus_128":      {"type": "lossy", "kbps": 128.0, "codec": "opus", "label": "Opus 128 kbps"},
    "opus_64":       {"type": "lossy", "kbps": 64.0, "codec": "opus", "label": "Opus 64 kbps"},
    "opus_32":       {"type": "lossy", "kbps": 32.0, "codec": "opus", "label": "Opus 32 kbps"},
    "pcm8_bestgain": {"type": "supplementary", "kbps": 352.8, "label": "8-bit at best-case gain"},
    "lp12k":         {"type": "audit", "kbps": None, "label": "Low-pass 12 kHz (shortcut audit)"},
}
SETTINGS = ["sr32k", "sr16k", "sr8k", "pcm8", "mp3_128", "mp3_64", "mp3_32", "opus_128", "opus_64", "opus_32"]
VERSION_SETS = {
    "main": ["ref"] + SETTINGS + ["pcm8_bestgain", "lp12k"],
    "audit_only": ["ref", "lp12k"],
    "esc": ["ref"] + SETTINGS,
}
CLAP_VERSIONS = {"main": ["ref"] + SETTINGS + ["pcm8_bestgain"], "audit_only": [], "esc": ["ref"] + SETTINGS}

# Classes and groups
GROUPS = {
    "animal": ["BirdChirping", "Frog", "Insect", "Lion", "Squirrel", "WingFlaping", "WolfHowl"],
    "environment": ["Fire", "Rain", "Silence", "Thunderstorm", "WaterDrops", "Wind"],
    "human": ["Chop", "Clapping", "Firework", "Footsteps", "Generator", "Gunshot", "Helicopter", "Speaking",
              "TreeFalling", "VehicleEngine", "Whistling"],
}
CLASSES24 = [c for g in GROUPS.values() for c in g]
CLASSES26 = sorted(CLASSES24 + ["Handsaw", "Chainsaw"])
GROUP_OF = {c: g for g, cs in GROUPS.items() for c in cs}
GROUP_OF.update({"Handsaw": "human", "Chainsaw": "human"})
MERGE = {"Axe": "Chop", "WoodChop": "Chop"}
ESC_MAP = {"chirping_birds": "BirdChirping", "crickets": "Insect", "frog": "Frog", "crackling_fire": "Fire",
           "rain": "Rain", "thunderstorm": "Thunderstorm", "water_drops": "WaterDrops", "wind": "Wind",
           "helicopter": "Helicopter", "engine": "VehicleEngine", "fireworks": "Firework",
           "footsteps": "Footsteps", "clapping": "Clapping"}
CLASSES13 = [c for c in CLASSES24 if c in ESC_MAP.values()]
DUPLICATE = "8_10811.wav"
DOWNMIX_LOUDER_DB = -6.0

# Splits and training
SEED = 42
FOLDS = 5
CNN = {"lr": 1e-3, "batch": 32, "epochs": 60, "ckpt_every_s": 180}
CNN_SEEDS = [1, 2, 3]
# 100,000 draws (was 10,000): at 10,000 one bound sat within 0.001 of the margin (Stage 4 review)
BOOT = {"n": 100000, "seed": 20261101, "lo": 0.5, "hi": 99.5, "margin": 0.02}
BOOT_QUANTILES = [0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 25, 50, 75, 90, 95, 97.5, 99, 99.5, 99.75, 99.9, 99.95]
