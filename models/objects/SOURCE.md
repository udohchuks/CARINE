# Scanned Object Assets

## YCB Object Set (default catalog: `configs/objects/catalog.yaml`)

- **Upstream dataset:** YCB Object and Model Set (Calli et al., ICAR 2015), CC-BY 4.0.
- **Mirror:** `ll4ma-lab/ycb-fixed-meshes` (`google_16k`).
- **Import script:** `tools/import_ycb.py` (can import additional YCB models via `--add name=ycb_id`).

| Local name | Upstream YCB model | Notes |
|---|---|---|
| `lemon` | `014_lemon` | Centered, scaled 0.85× |
| `strawberry` | `012_strawberry` | Centered |
| `plum` | `018_plum` | Centered, scaled 0.90× |
| `peach` | `015_peach` | Centered, scaled 0.85× |
| `pear` | `016_pear` | Centered, scaled 0.80× |
| `marker` | `040_large_marker` | Centered |
| `padlock` | `038_padlock` | Centered, scaled 0.76× |
| `clamp` | `050_medium_clamp` | Centered, scaled 0.55× |
| `foam_brick` | `061_foam_brick` | Centered |
| `sponge` | `026_sponge` | Centered, scaled 0.65× |

## Google Scanned Objects (`configs/objects/catalog_gso.yaml`)

- **Upstream dataset:** Google Scanned Objects (Downs et al., ICRA 2022), CC-BY 4.0.
- **MuJoCo conversion source:** `kevinzakka/mujoco_scanned_objects` at commit `6ff8d275cebfd5b47e49685e3cfbe64b20e49a3c`.
- **Import script:** `tools/import_scans.py`.

| Local name | Upstream GSO model | Notes |
|---|---|---|
| `police_car` | `CITY_TAXI_POLICE_CAR` | Police car half extracted and axis-aligned |
| `school_bus` | `SCHOOL_BUS` | Centered |
| `robot_chrome` | `Android_Figure_Chrome` | Centered |
| `robot_orange` | `Android_Figure_Orange` | Centered |
| `robot_panda` | `Android_Figure_Panda` | Centered |
| `toy_dog` | `Toysmith_Windem_Up_Flippin_Animals_Dog` | Centered |
| `bull` | `Schleich_Hereford_Bull` | Centered, scaled 0.78× |
| `lion` | `Schleich_Lion_Action_Figure` | Centered |
| `ladybug` | `LADYBUG_BEAD` | Centered |
