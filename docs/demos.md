# Demos

Notebooks that open public stores with `engine="rustytree"`. They need no AWS
account. Each one runs by itself, and its first code cell names the packages to
install. The pages show the outputs of one saved run; the times depend on your
network. To run a notebook yourself, download it from
[`docs/demos/`](https://github.com/AtmoScale/rustytree/tree/main/docs/demos) on GitHub.

| Demo | What it shows | rustytree |
|---|---|---|
| [Short introduction](demos/demo.ipynb) | A CT scan of a chameleon in four resolutions: find your way in the small copy, read a part of the large one | 0.9.0 or newer |
| [ERA5 climate record](demos/demo_era5.ipynb) | The same data stored for maps and for time series: one world map, and 86 years of hourly temperature | newer than 0.9.0 |
| [Weather radar archive](demos/demo_radar.ipynb) | 185 groups opened with `engine="zarr"` and with rustytree, `lazy_indexes=True`, `group_filter=`, and a plot of one scan | 0.9.0 or newer |

```{toctree}
:maxdepth: 1
:hidden:

Short introduction <demos/demo>
ERA5 climate record <demos/demo_era5>
Weather radar archive <demos/demo_radar>
```
