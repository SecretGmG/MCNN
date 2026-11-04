"""Build the exact 4x4 hexadecimal classifier and its annotated ROM."""

from __future__ import annotations

import argparse
from pathlib import Path

import mcschematic

from mcnn.hex_classifier import (
    DISPLAY_SIDE,
    HEX_GLYPHS,
    build_hex_classifier,
    hex_classifier_manifest,
    hex_classifier_program,
    verify_hex_classifier,
)
from mcnn.rom_schematic import save_rom


ROM_SIGN_TEXTS = (
    ("4x4 HEX", "classifier ROM", "0/1 bitmap in", "scores 0-F out"),
    ("Runtime", "264 RT", "26.4 seconds", "incl. handoff"),
)


def build_glyph_reference_schematic() -> mcschematic.MCSchematic:
    """Arrange the 16 canonical 4x4 glyphs in a white-separated grid."""
    schematic = mcschematic.MCSchematic()
    grid_size = DISPLAY_SIDE * DISPLAY_SIDE + DISPLAY_SIDE - 1
    for x in range(grid_size):
        for z in range(grid_size):
            schematic.setBlock((x, 0, z), "minecraft:white_concrete")

    stride = DISPLAY_SIDE + 1
    for glyph_index, glyph in enumerate(HEX_GLYPHS):
        origin_x = (glyph_index % DISPLAY_SIDE) * stride
        origin_z = (glyph_index // DISPLAY_SIDE) * stride
        for row, pixels in enumerate(glyph):
            for column, pixel in enumerate(pixels):
                if pixel == "1":
                    schematic.setBlock(
                        (origin_x + column, 0, origin_z + row),
                        "minecraft:black_concrete",
                    )
    return schematic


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
        sign_texts=ROM_SIGN_TEXTS,
    )
    glyphs_path = args.output_dir / "canonical_glyphs.schem"
    build_glyph_reference_schematic().save(
        str(args.output_dir), glyphs_path.stem, mcschematic.Version.JE_1_21_5
    )
    print(model_path)
    print(schematic_path)
    print(manifest_path)
    print(glyphs_path)


if __name__ == "__main__":
    main()
