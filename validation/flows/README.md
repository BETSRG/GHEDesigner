# District power, energy and mass-flow validation

Run the checks from the repository root with the development environment installed.

```sh
uv run python validation/flows/check.py
```

The script starts with a four-hour hand calculation. It then runs seven district cases through the hydraulic solver, thermal solver and public CSV writer. Each covers 8,760 hours. The checks use hourly loads and pipe geometry from the inputs, mass flows observed during simulation, and the generated CSV reports.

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

Each imbalance is the largest absolute residual over all nodes or branches and all time steps. The electricity difference compares the integral reconstructed from the CSV with the system's full-precision total.

| District case                                              | Steps | Node mass imbalance (kg/s) | Branch heat imbalance (W) | Pumping (kWh) | Total electricity (kWh) | Electricity difference (Wh) |
| ---------------------------------------------------------- | ----: | -------------------------: | ------------------------: | ------------: | ----------------------: | --------------------------: |
| 1 field, 1 building, fixed COP and four-hour cycle         | 8,760 |                          0 |                  3.64e-12 |        39.427 |               8,799.427 |                       0.190 |
| 1 field, 1 building, temperature-dependent COP             | 8,760 |                          0 |                   8.23e-8 |        23.576 |               1,669.794 |                     0.00180 |
| 1 field, 1 building, source/sink heat exchanger            | 8,760 |                          0 |                  3.52e-11 |     2,063.236 |              42,337.258 |                       0.211 |
| Same exchanger with specified loss and a main fitting      | 8,760 |                          0 |                  3.52e-11 |     3,774.261 |              44,048.282 |                       0.248 |
| 3 fields, 6 buildings, one-pipe hybrid time grid           |   171 |                   3.55e-15 |                  3.75e-10 |     2,385.820 |             445,548.676 |                       0.800 |
| 3 fields, 6 buildings, Baltimore two-pipe performance maps | 8,760 |                   3.91e-14 |                   3.42e-7 |     9,152.967 |             361,667.841 |                     0.00510 |
| 3 fields, 6 buildings, one-pipe horizontal heat transfer   | 8,760 |                   3.55e-15 |                   1.92e-9 |     8,734.066 |             449,688.518 |                     0.00454 |

## Balance checks

- **Mass flow.** Sum signed incoming and outgoing branch mass flows at every node, including bypasses. The maximum allowed imbalance is 1e-9 kg/s. For fields with local pumps, reconstruct the total pump flow from the branch flow and the configured minimum. Compare the reported local recirculation with their difference.
- **Compressor power.** Divide each mode's load by its fixed COP or independently evaluate its input performance polynomial at the applicable bounded temperature. Compare heating, cooling and combined compressor power with the CSV. Heating extracts the delivered load less electrical power. Cooling rejects the delivered load plus electrical power.
- **Heat transfer.** Calculate the heat gained by the fluid in each branch as mass flow magnitude × specific heat × outlet-to-inlet temperature rise. Compare this with the building source load, borefield heat transfer, source/sink exchanger effectiveness calculation, or horizontal pipe's ground transfer and fluid storage. Check each branch and the closed loop to 1e-5 W.
- **Pipe pressure loss.** Compute each main's signed pressure drop from diameter, length, viscosity, density, flow, roughness and fitting coefficient. Use the Poiseuille equation below Reynolds number 2,300 and the Haaland friction factor above it. For the single U-tubes in these studies, divide local field flow among the parallel boreholes and calculate smooth-pipe friction over twice the drilled depth using fluid properties at the mean borehole temperature. Compare total Pa and Pa per metre of borehole depth or horizontal segment length against the CSV to four decimal places.
- **Pump power.** Sum losses around the one-pipe loop. On two-pipe networks, sum signed losses along both mains to each station, find the governing active field, and add the operating equipment loss at each building. Convert the required head to electrical power using volume flow and the applicable wire-to-water efficiency. Separately check local field pumps against their configured reference heads and minimum circulation. Reconcile building and field subtotals, distribution pump power and the network total at every interval.
- **Energy.** Compare integrated heating and cooling with the original hourly series, allowing a relative tolerance of 1e-8 for hybrid aggregation. For annual electricity, sum all compressor powers and the network pump total once per interval. Multiply by the interval lengths reconstructed from the CSV elapsed hours. The tolerance accounts for four-decimal rounding of power and time.

## Hydraulic validation cases

In the one-pipe design-point check, 1 kg/s flows through the exchanger and its parallel bypass is closed. The exchanger drops 20 kPa and the main drops 8 kPa. At a fluid density of 1,000 kg/m³, the volume flow is 0.001 m³/s. The pump therefore delivers 28 W of hydraulic power and draws 56 W at 50% efficiency. In the annual exchanger study, the case with a 20 kPa reference loss and a fitting loss coefficient of 2 uses 1,711.024 kWh more electricity than the case without those losses.

In the Baltimore two-pipe case, each building pump supplies the governing heat pump's 25 kPa equipment loss plus the signed pressure rise between the supply and return taps. The check uses a minimum pump rise of zero and the network pump's wire-to-water efficiency. The building pumps consume 6,117.605 kWh and the field pumps consume 3,035.362 kWh, giving 9,152.967 kWh of pumping for the year.

In the low-flow check, water moves at 1 cm/s through a 100 m pipe with a 50 mm inside diameter. This gives a Reynolds number of 500, well within the laminar range. The test checks that the pressure falls by 12.8 Pa from inlet to outlet in either flow direction.

These checks establish numerical conservation and reporting consistency for the listed cases. Calibration against measured plant performance is a separate validation task.
