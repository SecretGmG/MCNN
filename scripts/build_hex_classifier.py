"""Build the exact 4x4 hexadecimal classifier and its annotated ROM."""

from __future__ import annotations

import argparse
from pathlib import Path

from mcnn.hex_classifier import (
    build_hex_classifier,
    hex_classifier_manifest,
    hex_classifier_program,
    verify_hex_classifier,
)
from mcnn.rom_schematic import save_rom


ROM_SIGNS = (
    (
        (1, 0, 1),
        ("4x4 HEX", "classifier ROM", "outputs 0-F", "Hamming scores"),
    ),
    (
        (3, 0, 1),
        ("Runtime", "264 RT", "26.4 seconds", "incl. handoff"),
    ),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("artifacts/hex4_classifier")
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    network = build_hex_classifier()
    model_path = network.save(args.output_dir / "model.pt")
    verification = verify_hex_classifier(network)
    if not verification["all_scores_exact"]:
        raise RuntimeError("exhaustive classifier verification failed")

    program = hex_classifier_program()
    timing = network.timing(include_output_handoff=True)
    if program.duration_rt != timing["first_result_redstone_ticks"]:
        raise RuntimeError("ROM duration and network timing disagree")
    if program.duration_rt != 264:
        raise RuntimeError(f"unexpected classifier duration: {program.duration_rt} RT")

    manifest = hex_classifier_manifest(network, program, verification)
    schematic_path, manifest_path = save_rom(
        args.output_dir,
        "hex4_classifier_rom",
        program,
        manifest,
        signs=ROM_SIGNS,
    )
    print(model_path)
    print(schematic_path)
    print(manifest_path)


if __name__ == "__main__":
    main()
