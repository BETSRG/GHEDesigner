# District power, energy and mass-flow validation

Run the checks from the repository root with the development environment installed.

```sh
uv run python validation/flows/check.py
```

The script starts with a four-hour hand calculation. It then runs six district cases through the hydraulic solver, thermal solver and public CSV writer. Each covers 8,760 hours. The script reads hourly loads directly from the case inputs, observes each hydraulic solution and reads the generated reports from a temporary directory. It stops on the first failed balance.

The next checks compare hourly and aggregated load histories, replay two district sizing decisions and reconcile all ten cases in the two example parametric studies. [Load aggregation, district sizing and parametric studies](aggregation-and-sizing.md)

## Start with one heat pump

Repeat the following cycle 2,190 times. Heating COP is 4 and cooling COP is 3. Positive ground heat transfer denotes extraction.

| Operating mode | Heating delivered (W) | Cooling delivered (W) | Compressor electricity (W) | Ground heat extraction (W) |
| -------------- | --------------------: | --------------------: | -------------------------: | -------------------------: |
| Heating        |                 4,000 |                     0 |                      1,000 |                      3,000 |
| Cooling        |                     0 |                 3,000 |                      1,000 |                     −4,000 |
| Simultaneous   |                 4,000 |                 3,000 |                      2,000 |                     −1,000 |
| Idle           |                     0 |                     0 |                          0 |                          0 |

The standalone load converter reproduced all four values at every repetition. The first district case uses the same cycle and independently checks each compressor's reported power. The compressors consume 8,760 kWh over the year. Circulation adds 39.427 kWh.

## Increase system complexity

Results below are from the solver at commit `b481ccc9`. Each imbalance is the largest absolute residual over all nodes or branches and all time steps. The electricity difference compares the integral reconstructed from the CSV with the system's full-precision total.

| District case                                              | Steps | Node mass imbalance (kg/s) | Branch heat imbalance (W) | CSV electricity (kWh) | Electricity difference (Wh) |
| ---------------------------------------------------------- | ----: | -------------------------: | ------------------------: | --------------------: | --------------------------: |
| 1 field, 1 building, fixed COP and four-hour cycle         | 8,760 |                          0 |                  3.64e-12 |             8,799.427 |                       0.190 |
| 1 field, 1 building, temperature-dependent COP             | 8,760 |                          0 |                   8.23e-8 |             1,669.794 |                     0.00180 |
| 1 field, 1 building, source/sink heat exchanger            | 8,760 |                          0 |                  3.52e-11 |            42,337.258 |                       0.211 |
| 3 fields, 6 buildings, one-pipe hybrid time grid           |   171 |                   3.55e-15 |                  5.92e-10 |           445,548.676 |                       0.800 |
| 3 fields, 6 buildings, Baltimore two-pipe performance maps | 8,760 |                   3.55e-14 |                   3.41e-7 |           357,216.058 |                     0.00542 |
| 3 fields, 6 buildings, one-pipe horizontal heat transfer   | 8,760 |                   3.55e-15 |                   1.79e-9 |           449,688.518 |                     0.00454 |

## Balance checks

- **Mass flow.** Sum signed incoming and outgoing branch mass flows at every node, including bypasses. The maximum allowed imbalance is 1e-9 kg/s. For fields with local pumps, reconstruct the total pump flow from the branch flow and the configured minimum. Compare the reported local recirculation with their difference.
- **Compressor power.** Divide each mode's load by its fixed COP or independently evaluate its input performance polynomial at the applicable bounded temperature. Compare heating, cooling and combined compressor power with the CSV. Heating extracts the delivered load less electrical power. Cooling rejects the delivered load plus electrical power.
- **Heat transfer.** Calculate the heat gained by the fluid in each branch as mass flow magnitude × specific heat × outlet-to-inlet temperature rise. Compare this with the building source load, borefield heat transfer, source/sink exchanger effectiveness calculation, or horizontal pipe's ground transfer and fluid storage. Check each branch and the closed loop to 1e-5 W.
- **Pump power.** Reconstruct pump electrical input from flow, pressure rise or configured loss, fluid density and efficiency. Check the active building mode, local field pump, distribution pump and two-pipe building pumps where installed. Sum the reported component powers and compare with the network total.
- **Energy.** Compare integrated heating and cooling with the original hourly series, allowing a relative tolerance of 1e-8 for hybrid aggregation. For annual electricity, sum all compressor powers and the network pump total once per interval. Multiply by the interval lengths reconstructed from the CSV elapsed hours. The tolerance accounts for four-decimal rounding of power and time.

## Discrepancy corrected

On `cleanups`, the one-field variable-COP case had a peak building heat imbalance of 0.04171 W. The Baltimore two-pipe case reached 28.79433 W at elapsed hour 2,886 in `building1_htg_clg`. The thermal matrix used a tangent to the performance curve at the preceding inlet temperature. The power calculation evaluated the bounded curve at the newly solved inlet temperature.

The thermal solve now uses that tangent for its initial estimate and updates active heat-pump rows until their heat balances close at the solved inlet. Ground and pipe history advance once per time step. Eleven rows changed at the stored precision in the one-field regression CSV.

These checks establish numerical conservation and reporting consistency for the listed cases. Calibration against measured plant performance is a separate validation task.
