
import argparse
import numpy as np
from pathlib import Path

from us_system import build_window, K_UMBRELLA

# ── Window grid ───────────────────────────────────────────────────────────────
XI_MIN    = 5.0      # Å  closest approach
XI_MAX    = 60.0     # Å  fully separated
N_WINDOWS = 26
WINDOW_CENTERS = np.linspace(XI_MIN, XI_MAX, N_WINDOWS)

# ── Simulation length ─────────────────────────────────────────────────────────
NUM_STEPS_EQ   = 5e5    # ~10 ns equilibration  (written but discarded in analysis)
NUM_STEPS_PROD = 2.5e7  # ~500 ns production
NUM_STEPS      = NUM_STEPS_EQ + NUM_STEPS_PROD
OUTPUT_PERIOD  = 1e4    # save every 0.2 ns


def window_dir(idx: int) -> str:
    xi0 = WINDOW_CENTERS[idx]
    return f'us_window_{idx:03d}_xi{xi0:.1f}'


def run_window(idx: int, gpu: int, dry_run: bool):
    xi0 = WINDOW_CENTERS[idx]
    d   = "windows"

    print(f'Window {idx:03d}  ξ₀ = {xi0:6.1f} Å  →  {d}  (gpu={gpu}, dry_run={dry_run})')

    build_window(
        xi0          = xi0,
        gpu          = gpu,
        dry_run      = dry_run,
        num_steps    = NUM_STEPS,
        output_period= OUTPUT_PERIOD,
        directory    = d,
    )


def print_summary():
    print()
    print('Umbrella sampling windows')
    print(f'  N_WINDOWS  = {N_WINDOWS}')
    print(f'  ξ range    = {XI_MIN:.1f} – {XI_MAX:.1f} Å')
    print(f'  spacing    = {(XI_MAX - XI_MIN)/(N_WINDOWS-1):.2f} Å')
    print(f'  K_UMBRELLA = {K_UMBRELLA} kcal/mol/Å²')
    print(f'  num_steps  = {NUM_STEPS:.0e}  ({NUM_STEPS * 20e-6 * 1e3:.0f} ns)')
    print()
    print('Window directories:')
    for i, xi0 in enumerate(WINDOW_CENTERS):
        print(f'  [{i:03d}]  ξ₀ = {xi0:6.1f} Å   {window_dir(i)}')
    print()


def main():
    parser = argparse.ArgumentParser(description='Umbrella sampling launcher')
    parser.add_argument('--window', type=int, default=None,
                        help='Index of single window to run (0-based). '
                             'If omitted, runs all windows.')
    parser.add_argument('--gpu', type=int, default=0,
                        help='GPU index (default: 0)')
    parser.add_argument('--dry_run', action='store_true',default=True,
                        help='Write input files only; do not execute ARBD')
    parser.add_argument('--summary', action='store_true',
                        help='Print window summary and exit')
    args = parser.parse_args()

    if args.summary:
        print_summary()
        return

    print_summary()

    if args.window is not None:
        # Single window
        if args.window < 0 or args.window >= N_WINDOWS:
            raise ValueError(f'--window must be in range 0–{N_WINDOWS-1}')
        run_window(args.window, args.gpu, args.dry_run)
    else:
        # All windows sequentially
        for i in range(26,N_WINDOWS):
            run_window(i, args.gpu, args.dry_run)

