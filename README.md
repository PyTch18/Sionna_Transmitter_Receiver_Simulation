# Ray-Tracing Channel Model of Pankow, Berlin (Sionna RT)

I built this for the Mobile Communication Networks course at GIU Berlin. It uses NVIDIA Sionna RT to simulate wireless channels in a 3D model of part of Pankow, Berlin. One transmitter covers a street with 15 receivers along it, at 3.5 GHz and 28 GHz, and the code works out the path loss, power delay profile (PDP) and RMS delay spread.

## Setup

- Scene: Pankow street canyon, exported to Mitsuba XML (`Areas/Pankow/Pankow.xml`)
- Transmitter: one antenna at about 10 m height
- Receivers: 15 along the street at about 1.5 m height
- Frequencies: 3.5 GHz and 28 GHz
- Ray tracing: line of sight, reflection, refraction and diffraction, with a max depth of 3

The script uses Mitsuba to find the scene bounds and the street corridor, so every transmitter and receiver ends up inside the map.

## Results

- `3.5GHz_Lp.png`, `28GHz_Lp.png`: path loss against distance for each frequency
- `PDP.png`: power delay profile and RMS delay spread for one receiver
- `pankow_rays_3GHz.png`, `pankow_rays_28GHz.png`: 3D renders of the traced rays

The full write-up is in `Sionna_Project_Report.pdf`.

## Running it

You need Python 3.11. A CUDA GPU helps a lot with speed.

```
python -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
pip install tensorflow sionna mitsuba matplotlib numpy jupyter
```

Sionna and Mitsuba have to be compatible versions. `Imports_Tester.py` checks which Sionna modules your install provides, since their import paths change between releases.

Then use either:

- `python Sionna_Code.py` to run everything and save the ray renders, or
- `Interactive_Simulation.ipynb` to run it step by step. The `scene.preview(...)` cells open an interactive 3D view of the rays.

The settings (`num_rx`, `frequencies`, transmitter height and so on) are near the top of each file. If you move the scene, update `scene_path`.

## Files

| Path | What it is |
| --- | --- |
| `Sionna_Code.py` | Full simulation script |
| `Interactive_Simulation.ipynb` | Notebook version with 3D previews |
| `Imports_Tester.py` | Checks the Sionna imports |
| `Areas/Pankow/` | The Pankow scene used in the project |
| `Areas/Uni/`, `Areas/osm/` | Other scenes and OpenStreetMap exports I tried |
| `Mitsuba/` | Mitsuba Blender add-on, for exporting scenes from Blender |
| `Project_Description.pdf` | Course brief |
| `Sionna_Project_Report.pdf` | Report |

## Author

Amr Mohsen
