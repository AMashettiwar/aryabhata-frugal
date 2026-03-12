# aryabhata-frugal

Lightweight interpretable math approximations for edge AI — inspired by Aryabhata's *Aryabhatiya* (499 CE).

## Install
```bash
pip install aryabhata-frugal
```

## Quick Start
```python
from aryabhata_frugal import AryabhataSine, EpicyclicForecaster, sqrt

s = AryabhataSine()
print(s.sin(45))   # 0.70710678

model = EpicyclicForecaster(n_cycles=3)
model.fit(my_time_series)
print(model.explain())
```

## License
MIT © Ankith Mashettiwar
