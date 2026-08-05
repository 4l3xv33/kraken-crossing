# Artwork and asset provenance

The ship, Kraken, whirlpool, treasure chest, and ocean artwork in this repository was generated with OpenAI image generation on August 4, 2026, specifically for Kraken Crossing. The original prompts requested isolated, top-down, moonlit nautical game assets in a cohesive stylized 3D-painted aesthetic.

The larger chroma-key generation files are intentionally not included. Clean transparent artwork is retained in `kraken_crossing/assets/base/`. The deterministic `tools/build_spritesheets.py` script converts those images into the compact animation sheets under `kraken_crossing/assets/runtime/`.

Ship rotation, movement interpolation, cannon flashes, cannonballs, splashes, sinking, treasure glow, whirlpool rotation, and Kraken defeat frames are composed or derived locally by the renderer and asset-build script.

Unless stated otherwise, the artwork included in this repository is distributed under the repository's MIT License.
