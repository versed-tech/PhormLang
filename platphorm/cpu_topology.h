#pragma once

// How many physical cores a compute-bound pool should use: those this process may run on that have
// a level 3 cache behind them. A second hardware thread of a core adds little to such work, and the
// low-power cores some hybrid laptops keep outside the shared cache hold back what waits on them.
// Where no core has a level 3 cache, every physical core counts. At least 1.
int phorm_compute_core_count();
