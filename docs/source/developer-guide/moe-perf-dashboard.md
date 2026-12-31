---
html_theme.sidebar_secondary.remove: true
---

(moe-perf-dashboard)=

# MoE Perf Dashboard

```{eval-rst}
.. trtllm_moe_dashboard::
```

```{note}
Starting with 1.4.0rc7, weekly sweeps skip a backend (CUTLASS or DENSEGEMM) or communication method (DEEPEP or DEEPEPLOWLATENCY) only if it missed the Top 3 at the same deployment point in all three previous weekly sweeps.

The 1.4.0rc9 sweep covered only GB300 and Vera Rubin due to limited B300 availability.

N/A means the configuration uses the same combine path with or without `--use_low_precision_moe_combine`.
```
