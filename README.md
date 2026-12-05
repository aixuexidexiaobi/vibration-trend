# Vibration Trend Classification and Onset Estimation

Classifies a sensor vibration series into `sustained_rise`, `step_stable`,
`spike_recovery`, `no_change`, or `insufficient_data`, and estimates the
change onset time when there is one.

`main.py` (Python 3.13, standard library only) reads one JSON line
`{"timestamps": [...], "values": [...]}` from
`MAKEFUN_INPUT_DIR/<id>.in` and writes `{"label": ..., "onset_time": ...}`
to `MAKEFUN_OUTPUT_DIR/<id>.out`.

The detector works in log-amplitude space: it splits off inactive floor
readings, removes isolated glitches for estimation, fits flat / step /
rise / spike models on robust count-based bins of the active readings,
applies the evidence rules (minimum counts and spans before and after a
change, end-of-series rules), and refines the onset from the fitted
changepoint or from where the series leaves its baseline envelope.

Built for the make.fun competition
`u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08`.
