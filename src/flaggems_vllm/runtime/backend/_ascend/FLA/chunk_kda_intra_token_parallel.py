# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0


def get_intra_launch(kernel, tokens, head_tiles):
    # CANN takes a 16-bit physical block count for the entire launch grid.
    max_blocks = 65535
    tiles = tokens * head_tiles
    if tiles <= max_blocks:
        return kernel[(tokens, head_tiles)]

    def launch(*args, **kwargs):
        for base in range(0, tiles, max_blocks):
            grid = (min(tiles - base, max_blocks),)
            kernel[grid](*args, **kwargs, tile_base=base)

    return launch
