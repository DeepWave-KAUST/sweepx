# Paper figures

Each page reproduces figures of one paper with the losses of `sweepx.loss`.  The
figures are computed here; where a paper leaves a setting out, the page says what
was used instead.

| Page | Paper and figures | Loss | Needs |
|---|---|---|---|
| [Local traveltime differences](local_traveltime_hu2020.ipynb) | Hu et al. 2020, Figures 1 to 6 | [Local traveltime](../losses/local_traveltime.md) | CPU, a few seconds |
| [Quadratic Wasserstein distance of shifted signals](w2_engquist2014_yang2018.ipynb) | Engquist & Froese 2014, Figures 1.1 and 4.3 (4.3 in part); Yang et al. 2018, Figures 4 and 5 | [2-Wasserstein](../losses/w2.md) | CPU, a few seconds |

To run a page:

```bash
pip install sweepx jupyterlab
cd docs/loss/examples
jupyter lab
```
