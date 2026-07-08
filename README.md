# Enhanced Quadratic Interpolation Optimization (eQIO)

This repository contains the reference Python implementation of the Enhanced Quadratic Interpolation Optimization (eQIO) algorithm proposed in the following publication:

**Optimal Control of a Heat Flow System via Novel Enhanced Quadratic Interpolation Optimization Tuned 2DOF-PID Controller**

## Requirements

- Python 3.x
- NumPy

## Usage

```python
from eqio_optimizer import Quadratic_Interpolation_optimization_enhanced
```

The optimizer is problem-independent and can be applied to any bounded continuous optimization problem by supplying:

- objective function
- lower bounds
- upper bounds

## License

MIT License