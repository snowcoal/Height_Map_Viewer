# Height_Map_Viewer

Use current stable Rust and the committed dependency lockfile: **cargo build --locked** and **cargo test --locked**. The CPU suite uses generated inputs and does not need the editor, a window, or a GPU. The separate hardware smoke test is **cargo test --release --locked gpu_capture -- --ignored**. Keep the editor repository untouched and generated caches, images, and captures under the ignored **local/** directory.

PowerShell: prepare → find → probe → render, without GUI automation:

~~~powershell
$hmv = './target/release/hmv.exe'
cargo build --release --locked
$sample = '../HeightMapEditor/outputs/rivertest_small'
& $hmv prepare --height "$sample/river_height.png" --mask "river=$sample/river_mask.png" --out ./local/demo --json
$r = & $hmv region ./local/demo --rect 0,0,8193,8193 --mask river --json | ConvertFrom-Json
$pixel = $r.result.masks[0].steepest_matching_pixel -join ','
if (-not $pixel) { throw 'No river samples found' }
& $hmv probe ./local/demo --pixel $pixel --json
& $hmv render ./local/demo --at $pixel --distance-m 1500 --pitch-deg=-55 --sea-level-m 1280 --size 1280x720 --out ./local/detail.png --save-scene ./local/detail.json --json
~~~

Give the user the render and scene; **hmv view --scene ./local/detail.json** reopens the camera. Coordinates are zero-based, and the rectangle uses exclusive right/bottom endpoints. Inspect the JSON error and exit status rather than parsing stderr progress.

Sea level is enabled at 1280 m by default. For `render` and `view`, use `--sea-level-m METERS` to set and show the plane, or `--no-sea-level` for an unobstructed terrain render. A saved scene keeps its water setting unless a flag overrides it; in render JSON, read `result.scene.style.sea_level.enabled` and `result.scene.style.sea_level.elevation_m`.
