# Load aggregation, district sizing and parametric studies

Run from the repository root. The measurements below use solver commit `5f2bb8fc`. The script generates its reports in a temporary directory and compares them before deleting them.

```sh
uv run python validation/flows/check_designs.py
```

## 1. Compare hourly aggregation with direct superposition

Each pair uses the same geometry, loads and 8,760 hourly intervals. The direct method retains every load change. The aggregated method progressively combines older loads into wider time bins. Minimum network and field circulation are zero in these cases.

| System                                                        | Hourly electricity (kWh) | Aggregated electricity (kWh) | Largest building inlet temperature difference (°C) |
| ------------------------------------------------------------- | -----------------------: | ---------------------------: | -------------------------------------------------: |
| One field, four-hour cycle, fixed COP                         |                8,798.606 |                    8,798.606 |                                             0.0025 |
| One field, temperature-dependent heat pump                    |                1,658.133 |                    1,658.096 |                                             0.0028 |
| Three fields, six buildings, horizontal pipes, daily shutdown |              439,347.719 |                  439,347.719 |                                             0.0259 |

- **One field.** The hand-calculated ground loads are +3,000, −4,000, −1,000 and 0 W, repeated for the year. The independent borefield calculation convolves changes in W/m with the field's unit-step ground response, then applies the borehole resistance to the current load. It matches every circulating hour of the direct solution within 1e-9 °C. The aggregated solution also matches over its initial nine one-hour bins. At the final solve the bins contain −39.42 MJ/m, equal to the signed integral of the completed intervals.
- **Temperature-dependent heat pump.** The one-building demo uses an inlet-temperature performance map. The check recalculates compressor power from each solved inlet temperature and commanded mass flow from the preceding inlet temperature and the capacity curve. Aggregation changed annual electricity by −0.037 kWh.
- **Horizontal pipes.** The Baltimore horizontal-pipe loads are set to zero in the last hour of every day. Each branch must balance advected heat, ground exchange and the change in fluid storage through shutdown and restart. Maximum branch imbalance was 2.27e-9 W across both methods. The fixed-COP cases reproduced the same annual electricity at the CSV precision.

The comparison permits a peak building temperature difference of 0.5 °C and a relative electricity difference of 0.1% for the performance-map case. These are regression thresholds for these inputs. The separate conservation checks use 1e-9 kg/s at each node and 1e-5 W at each branch.

## 2. Size a district and replay the selected geometry

The row-wise case uses the three-field demo over one year with the middle field fixed at 48 boreholes of 100 m. The BUPCRS case uses the three-field, six-building demo and its full 20-year horizon. Each run checks heating and cooling energy against the source data for **each simulated year**. Electricity includes every compressor and the network pump total, integrated over the unequal hybrid intervals.

| Sizing case                                        | Hybrid intervals | Boreholes | Total drilling (m) | Margin to closest building EFT limit (°C) | Electricity over the run (kWh) |
| -------------------------------------------------- | ---------------: | --------: | -----------------: | ----------------------------------------: | -----------------------------: |
| One fixed field, two row-wise fields               |              149 |       162 |         15,487.500 |                                  0.004094 |                    497,958.854 |
| Three sizable fields, BUPCRS with borehole removal |              514 |       340 |        32,007.8125 |                                  0.009078 |                  9,835,011.457 |

The checks count the exported coordinates, sum the individual drilled lengths, check field-height bounds and recompute the largest EFT excess from the building inlets. They compare those values with the final search row. A fresh network then runs the selected coordinates and heights on the original time grid. Both time-series reports reproduce within 0.000102 in the reported units, allowing one digit at the CSV precision. The 20-year electricity integral differs from the full-precision solver total by 9.12 Wh.

## 3. Reconcile the parametric study reports

The two shipped BUPCRS studies vary grout conductivity, paired pipe diameters and station order over one year. The script checks power, heat and mass flow for every candidate, reconstructs each row's drilling, EFT excess and MWh, verifies the requested combinations, and ranks candidates by feasibility and drilling using full-precision geometry and temperatures. It then compares the winning simulation CSV, search CSV and coordinate JSON byte for byte with the reports captured for that candidate.

| Study         | Cases checked | Selected case (one-based) | Boreholes | Drilling (m) | Closest EFT margin (°C) | Electricity (MWh) |
| ------------- | ------------: | ------------------------: | --------: | -----------: | ----------------------: | ----------------: |
| Enumerated    |             2 |                         2 |       142 |   12,383.398 |                0.017403 |        494.187054 |
| Combinatorial |             8 |                         8 |       142 |   12,383.398 |                0.017403 |        494.187054 |

Both studies selected the original station order, grout conductivity of 2.8 W/(m·K) and pipe inner/outer diameters of 0.04/0.05 m. Across the ten simulations, the largest node mass imbalance was 7.11e-15 kg/s and the largest branch heat imbalance was 3.01e-9 W. Integrating the rounded time-series CSV differed from the solver's full-precision electricity by at most 14.2 Wh. All summary rows agreed at the study CSV's two-decimal precision, and both exported winners matched their candidate reports.

## Issues corrected

1. **Borefield history during shutdown.** With circulation stopped every fourth hour, the aggregated history held −19.71 MJ/m instead of −39.42 MJ/m. The direct solver also missed a load change. The field now advances the previous interval's load on every step, including zero-flow steps. Both methods reproduced the expected 19.228441 °C mean borefield fluid temperature at the first restart.
2. **State carried between district sizing trials.** The fixed field accumulated old load changes across height trials. Control temperatures and exchanger hysteresis could also carry into the first step. Before the fix, the mixed row-wise sizing result reported a 233.45 °C limit violation, while a fresh run of the same geometry met the limit. Each trial now starts from its initial control state and builds its own load history. The corrected search and replay agree on the feasible design in the table.
3. **Stored heat in stagnant horizontal pipes.** With a four-hour shutdown cycle, one horizontal branch had 6.64 W of unexplained storage change in the first idle hour. The zero-flow equations set ground exchange to zero and assigned the upstream node temperature to the entire segment. Stagnant segments now exchange heat with the soil and evolve according to their own thermal capacity. The regression test checks each segment of both isolated and coupled pipes.
