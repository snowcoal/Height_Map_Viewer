# Height_Map_Viewer

**hmv** is a local Windows-first 3D terrain debugger. Load a grayscale heightmap and any number of aligned grayscale masks. Inspect original samples in the window or from a terminal, and save a scene that opens with the same camera and styling in either mode.

## Build and run

Use current stable Rust. On Windows, install the **Desktop development with C++** Visual Studio workload (MSVC and Windows SDK). Terrain rendering needs DX12 or Vulkan on Windows, Vulkan on Linux, or Metal on macOS. The CPU commands do not initialize graphics.

~~~powershell
cargo build --locked --release
cargo install --locked --path .
hmv --help
hmv view
~~~

The Windows build is available at [target/release/hmv.exe](target/release/hmv.exe); the install step is optional if you run that binary directly. Alternatively, start without an import by launching the executable with no arguments.

## Find a river crossing

~~~powershell
$sample = '../HeightMapEditor/outputs/rivertest_small'
hmv prepare --height "$sample/river_height.png" --mask "river=$sample/river_mask.png" --preset editor-example --out ./local/demo --json
hmv info ./local/demo --json
$found = hmv region ./local/demo --rect 0,0,8193,8193 --mask river --json | ConvertFrom-Json
$pixel = $found.result.masks[0].steepest_matching_pixel -join ','
hmv probe ./local/demo --pixel $pixel --json
hmv render ./local/demo --at $pixel --distance-m 1500 --yaw-deg 35 --pitch-deg=-55 --sea-level-m 1280 --size 1280x720 --out ./local/detail.png --save-scene ./local/detail.json --json
hmv view --scene ./local/detail.json
~~~

The rectangle is **[left, top, right, bottom)**. A mask's first match and steepest matching pixel are both reported; they are null if nothing matches. Ties use row-major order. Commands with **--json** write one object with **version**, **ok**, and **result** or **error** to stdout. Progress goes to stderr; errors have stable IDs such as **MASK_SIZE_MISMATCH**, **OUT_OF_BOUNDS**, **NO_GPU**, **TILE_BUDGET**, and **RENDER_TIMEOUT**.

## Sources, scale and scenes

- Height PNGs must be non-interlaced 8- or 16-bit grayscale. Masks must be aligned non-interlaced PNGs and can be grayscale, RGB, or indexed, with optional transparency. Mask samples are 8-bit; RGB colors are converted to rounded Rec.709 luma (black, white, and equal RGB values are unchanged). List masks in compositing order, bottom first; e.g. **--mask "river=maps/river mask.png" --mask "foam=maps/foam=mask.png"**. Only the first equals sign splits the name from the path. **--match river=1** changes the exact mask value for a layer; the default is 255, not “anything nonzero.” For matching pixels, PNG alpha scales the layer opacity: fully transparent pixels stay clear and partial alpha blends with the terrain.
- Coordinates are zero-based source pixels: x right, y down, origin top-left. World X points east, world Y up, and world Z south. New imports default to **200 km × 200 km** with a **32,000 m** elevation range and zero offset. The explicit **editor-example** preset still uses **100 km × 100 km**. Scale is editable, not derived from PNG metadata. Spacing is each world extent divided by its axis's sample count minus one. Elevation is offset + raw / encoding maximum × elevation range. Physical slope is the magnitude of the gradient from full-resolution, central or one-sided differences. It is not the editor's Minecraft thin-water rule.
- **Left-drag** orbits the picked terrain and **right-drag** looks around; both are inverted. **Middle-drag** pans normally, and **scroll up** zooms in at the cursor. Hold right mouse and use **WASD**, **Q/E**, and **Shift** to fly. Click terrain to inspect its original samples. The panel has top-down, reset, go-to pixel, fit-region, scale, legend, and overlay controls. The default ramp reaches yellow at 36° and red at 72°. Existing scenes keep their saved colors; use **Reset slope colors** to apply the new default. Vertical exaggeration does not change the slope or slope colors at a given LOD.
- **Show thin features** uses cached presence summaries for coarse tiles; the overview shows that at least one visible source sample matches, not its exact footprint. The first use of a layer/match pair may take time. Close-up overlays use the exact mask value and alpha at the nearest source pixel. The inspector and **probe** report both.
- Drop the **height PNG** onto the viewer window, then drop any **mask PNGs**. They appear in order in the import dialog. Click **Open** to load them together. New masks added in the GUI start at **At least 254** so near-white pixels aren't dropped; turn off **At least** to require the exact value. The CLI keeps the exact 255 default; use **--min-match river=254** with **prepare** or **view --height** for the same threshold behavior. Minimum-match imports also enable the thin-features overview. You can also use **Import PNGs…** to pick files. Imports report progress and can be cancelled. Automatic caches are placed in **.hmv-cache/** under the current directory. Saved scenes store camera, perspective, scale, layer style, and dataset identity; scene-relative paths resolve from the scene's directory.

## Sea level

The viewer and PNG renderer show a flat blue surface across the heightmap at **1280 m** by default. The surface hides lower terrain from above, but is invisible from below so you can fly underwater and inspect the terrain. Sea level uses the same physical elevation datum as `probe` and follows vertical exaggeration along with the terrain. It does not change terrain samples, slopes, or masks.

In the viewer, use the **Sea level** checkbox and meter field. With `hmv render` or `hmv view`, pass `--sea-level-m 1500` to show water at 1500 m or `--no-sea-level` to hide it. Without either option, commands using `--scene` keep the saved setting; older scenes without one use the default. For automated captures, `--save-scene` persists the setting, and `--json` reports it in `result.scene.style.sea_level` as `enabled` and `elevation_m`.

## Cache and rendering

Preparation decodes one PNG at a time in bounded strips into versioned, indexed tile packs. Exact level-zero samples and halos are retained; coarse geometry uses coincident source vertices with conservative bounds/error. A new generation is published only on success. Old immutable generations remain usable by running viewers. If you need to reclaim storage, remove unused caches or abandoned **building-*** directories when no import/view is using them. Normal cache opens do not need the PNGs; use **--strict** to verify their fingerprints. When preparing into an existing cache, unchanged source paths, lengths, and mtimes permit fast reuse; use strict mode if those attributes might not have changed after an edit.

The window streams frustum-visible patches, keeps parents onscreen while loading children, and caps tile residency independently on CPU/GPU (defaults **512/256 MiB**). The GPU estimate includes aligned tile payloads but not driver/window resources or the separately reported reusable-grid cache. Interactive detail can relax under budget pressure and the panel reports it. Offscreen capture does not relax the requested LOD: raise **--gpu-budget-mib**, reduce capture size, or widen the camera if the render fails on budget. Use **--timeout-s** to change the default 60-second settling/readback timeout.

## Validation and benchmark

~~~powershell
cargo test --locked
cargo test --locked --release gpu_capture -- --ignored
powershell -ExecutionPolicy Bypass -File ./scripts/benchmark.ps1
~~~

The first command requires no editor data, GPU or window. The separate GPU tests check overlay ordering, orientation, slope colors, LOD seams, and sea-level visibility from above and below. The Windows benchmark generates a deterministic **20,001 × 20,003** map row-by-row, runs the actual editor pair, and opens an automated 1080p flight for each. Use **-SkipWindow** for a CPU/offscreen-only run or **-SkipLarge** to benchmark just the editor pair. See [BENCHMARK.md](BENCHMARK.md) for the measured run.
