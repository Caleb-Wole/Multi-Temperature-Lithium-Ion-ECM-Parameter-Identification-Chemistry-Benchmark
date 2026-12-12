# Multi-Temperature Lithium-Ion ECM Parameter Identification & Chemistry Benchmark

A Python implementation of discrete-time **Equivalent Circuit Model (ECM)** and **Enhanced Self-Correcting (ESC)** parameter identification for lithium-ion batteries, benchmarking model complexity, thermal scaling, and hysteresis behavior across **NMC (LG 18650HG2)** and **LFP (CALCE A123 APR18650M1A)** cells.

Inspired by Prof. Gregory L. Plett's *Algorithms for Battery Management Systems* framework, this pipeline replaces MATLAB's `fminbnd` + subspace-ID workflow with a transparent, physically bounded **Variable Projection** solver (`scipy.optimize.differential_evolution` + `Nelder-Mead` + thin-QR bounded least squares) validated strictly on **unseen drive cycles**.

---

## Key Engineering Highlights

* **10× SOC Observability Gap (NMC vs. LFP):** At 25 °C, median mid-SOC $\vert{}\mathrm{d}\text{OCV}/\mathrm{d}z\vert{}$ drops from **8.84 mV/%SOC** on NMC to **0.90 mV/%SOC** on LFP (dipping below **0.5 mV/%SOC** across two wide plateaus), quantifying why identical voltage/hysteresis errors translate into an order-of-magnitude larger open-loop SOC ambiguity on LFP.
* **Hysteresis Efficiency (`ESC-1` vs. `2-RC`):** Adding hysteresis to a 1-RC model reduces unseen urban-cycle voltage RMSE by **12.6%–25.6%** across every temperature on both chemistries, matching or outperforming `2-RC` at ambient and warm temperatures with fewer dynamic RC branches.
* **Sub-Zero Self-Heating Ablation:** Feeding live cell surface temperature $T(t)$ into an Arrhenius-interpolated `2-RC` lookup table—with zero refitting—cuts unseen `US06` RMSE on LG HG2 by **−51.5 mV (−33.2%)** at −20 °C and **−53.7 mV (−37.9%)** at −10 °C.
* **Clean Arrhenius Scaling:** Identified LG HG2 resistances follow textbook Arrhenius kinetics across −20 °C to 40 °C, yielding activation energies of **$E_a(R_0) = 18.0\text{ kJ/mol}$** and **$E_a(R_{\text{tot}}) = 21.8\text{ kJ/mol}$**, with a metallic/tab resistance floor near ~16 mΩ above 25 °C.
* **Real-World Experimental Data Diagnostics:** Automated detection and handling of (1) a ~10% chronological capacity fade across the two-month LG HG2 test campaign (`2.873 Ah` → `2.583 Ah`), (2) a ~125 mΩ temperature-invariant 2-wire fixture contact resistance floor in the CALCE A123 test rig, and (3) an empty/rest-only `25degC` HWFET log file.

---

## Model Formulation & Identification Method

### Discrete-Time Enhanced Self-Correcting (ESC) Model
Following Plett's sign convention (**discharge current $i[k] > 0$, charge current $i[k] < 0$**), the cell states propagate at uniform sample interval $\Delta t = 1\text{ s}$:

$$z[k+1] = z[k] - \frac{\eta[k]\,\Delta t}{Q}\, i[k]$$

$$i_{R_j}[k+1] = \alpha_j\, i_{R_j}[k] + (1 - \alpha_j)\, i[k], \qquad \alpha_j = \exp\!\left(-\frac{\Delta t}{\tau_j}\right)$$

$$h[k+1] = A_H[k]\, h[k] - \bigl(1 - A_H[k]\bigr)\operatorname{sgn}(i[k]), \qquad A_H[k] = \exp\!\left(-\left\vert{}\frac{\eta[k]\, i[k]\, \gamma\, \Delta t}{Q}\right\vert{}\right)$$

$$v[k] = \operatorname{OCV}\!\bigl(z[k], T\bigr) + M\,h[k] + M_0\,s[k] - \sum_{j=1}^{n_{RC}} R_j\,i_{R_j}[k] - R_0\,i[k]$$

### Five-Model Benchmark Ladder
At every temperature, five nested structures are identified on a single training profile and evaluated open-loop on held-out drive cycles:

| Model | States | Linear Parameters ($\theta_{\text{lin}}$) | Nonlinear Parameters ($\theta_{\text{nl}}$) |
| :--- | :--- | :--- | :--- |
| **`0-RC`** | $z$ | $R_0$ | — |
| **`1-RC`** | $z, i_{R_1}$ | $R_0, R_1$ | $\tau_1$ |
| **`2-RC`** | $z, i_{R_1}, i_{R_2}$ | $R_0, R_1, R_2$ | $\tau_1, \tau_2$ |
| **`ESC-1`** | $z, i_{R_1}, h$ | $R_0, R_1, M, M_0$ | $\tau_1, \gamma$ |
| **`ESC-2`** | $z, i_{R_1}, i_{R_2}, h$ | $R_0, R_1, R_2, M, M_0$ | $\tau_1, \tau_2, \gamma$ |

### Identification Safeguards
1. **Anchored Stoichiometric OCV:** Cold-temperature C/20 sweeps hit voltage cutoffs before spanning `[0%, 100%]` SOC. Each temperature's C/20 curve is anchored onto the 25 °C stoichiometric SOC reference using its rested post-discharge and post-charge voltages, with missing boundary tails filled via Plett's linear entropic model $\operatorname{OCV}(z, T) = \operatorname{OCV}_0(z) + T\cdot \operatorname{OCV}_{\text{rel}}(z)$.
2. **Endpoint-Calibrated Dynamic Capacity ($Q_{\text{dyn}}$):** Calibrated strictly from the training cycle's rested endpoints ($Q_{\text{dyn}} = \Delta\text{Ah} / (z_0 - z_{\text{end}})$) to eliminate open-loop SOC drift caused by chronological aging without peeking at validation endpoints.
3. **Variable Projection with Physical Bounds:** Global `differential_evolution` + local `Nelder-Mead` optimize log-scaled $(\tau_1, \tau_2, \gamma)$ while an inner thin-QR BVLS solver (`scipy.optimize.lsq_linear`) finds exact non-negative resistances and caps hysteresis ($M \le \text{half-spread}_{30\text{--}70\%}$, $M_0 \le 0.5\cdot\text{half-spread}_{30\text{--}70\%}$) directly from each temperature's C/20 test.

---

## Benchmark Results

### 1. NMC vs. LFP Head-to-Head (Shared Temperatures: 0 °C, 25 °C, 40 °C)
Evaluated out-of-sample on urban drive cycles (**UDDS** for LG HG2 trained on LA92; **FUDS** for CALCE A123 trained on DST):

| Chemistry | Temp | Mid-SOC $\Vert{}\mathrm{d}\text{OCV}/\mathrm{d}z\Vert{}$ [mV/%SOC] | C/20 Half-Spread [mV] | $R_{\text{pol}} \cdot Q$ [mΩ·Ah] | 0-RC [mV] | 1-RC [mV] | ESC-1 [mV] | 2-RC [mV] | ESC-2 [mV] | Hysteresis Gain (1-RC / 2-RC) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **NMC** (LG HG2) | 0 °C | 8.97 | 29.7 | 190.8 | 61.4 | 38.3 | 28.5 | 27.8 | **24.4** | −25.6% / −12.2% |
| **NMC** (LG HG2) | 25 °C | 8.84 | 19.6 | 77.7 | 36.6 | 26.6 | **22.2** | 25.3 | 22.5 | −16.5% / −11.0% |
| **NMC** (LG HG2) | 40 °C | 8.66 | 17.1 | 59.1 | 33.6 | 26.8 | 23.4 | 25.7 | **23.2** | −12.6% / −9.9% |
| **LFP** (A123) | 0 °C | 1.15 | 51.5 | 153.7 | 77.5 | 46.3 | 36.1 | 36.0 | **32.4** | −22.0% / −10.0% |
| **LFP** (A123) | 25 °C | 0.90 | 25.7 | 80.7 | 38.6 | 23.5 | 20.6 | 19.3 | **18.5** | −12.7% / −4.0% |
| **LFP** (A123) | 40 °C | 0.92 | 29.7 | 54.3 | 26.9 | 15.8 | 12.4 | 11.7 | **11.5** | −21.4% / −1.7% |

![Equilibrium OCV, Observability Slope, and C/20 Half-Spread](results/figures/chemistry_ocv_and_slope.png)

![NMC vs. LFP Five-Model Unseen Urban Cycle Comparison](results/figures/chemistry_model_comparison.png)

*Note on $R_{\text{pol}} \cdot Q$:* Capacity-normalized polarization resistance $(R_1 + R_2)\cdot Q$ removes both cell capacity scaling and the ~125 mΩ 2-wire holder resistance present in the CALCE `R0` channel, revealing closely matched electrochemical impedance at 25 °C (**77.7** vs. **80.7 mΩ·Ah**) and 40 °C (**59.1** vs. **54.3 mΩ·Ah**).


---

### 2. LG HG2 (NMC) Full Multi-Temperature Ladder & Self-Heating Ablation (−20 °C to 40 °C)

At ambient and warm conditions, `2-RC` and `ESC-2` achieve **9.3–11.7 mV** RMSE on `LA92` and **16.4–18.8 mV** on unseen `US06`. Below 10 °C, aggressive `US06` pulses (up to 6C) warm the cell mid-cycle, causing an isothermal `2-RC` model to over-predict voltage sag. Updating `2-RC` parameters at every step from measured $T(t)$ via an Arrhenius lookup table eliminates over one-third of sub-zero error:

| Nominal Temp | $T_{\text{start}}$ → $T_{\text{peak}}$ | Isothermal `2-RC` RMSE | Live $T(t)$ LUT RMSE | Improvement |
| :--- | :---: | ---: | ---: | ---: |
| **−20 °C** | −19.8 °C → −14.6 °C | 154.87 mV | **103.42 mV** | **−51.45 mV (−33.2%)** |
| **−10 °C** | −9.9 °C → −4.7 °C | 141.69 mV | **87.96 mV** | **−53.74 mV (−37.9%)** |
| **0 °C** | −0.6 °C → +3.9 °C | 78.21 mV | **64.54 mV** | **−13.66 mV (−17.5%)** |
| **10 °C** | +9.3 °C → +12.4 °C | 55.51 mV | **44.07 mV** | **−11.44 mV (−20.6%)** |
| **25 °C** | +23.9 °C → +26.8 °C | 17.74 mV | **17.61 mV** | −0.14 mV (−0.8%) |
| **40 °C** | +38.4 °C → +40.8 °C | 18.81 mV | **18.81 mV** | +0.00 mV (0.0%) |

![LG HG2 Multi-Temperature Model Ladder](results/figures/lghg2_model_ladder.png)

![LG HG2 Arrhenius Resistance Scaling](results/figures/lghg2_arrhenius_params.png)

---

### 3. CALCE A123 (LFP) Residual Diagnostics

On unseen `25 °C FUDS`, `ESC-2` tracks terminal voltage within **±15–20 mV** across **5%–95% SOC** while removing the upper-SOC hysteresis bias seen in `2-RC`; the majority of total RMSE (`18.5 mV`) concentrates below **3% SOC**, where the steep LFP discharge knee amplifies tiny SOC offsets.

![CALCE A123 25°C Unseen FUDS 2-RC vs. ESC-2 Comparison](results/figures/diag_a123_25degC_FUDS_hysteresis.png)

---

## Repository Structure

```text
bms-ecm-benchmark/
├── data/raw/                       # Local lab datasets (gitignored; see Datasets below)
│   ├── lghg2/                      # McMaster LG HG2 (-20°C to 40°C .mat / .csv)
│   └── calce_a123/                 # CALCE A123 (0°C, 25°C, 40°C Arbin .xlsx)
├── src/
│   ├── data_loader.py              # Unified loaders (.mat, Digatron .csv, Arbin .xlsx) & resampling
│   ├── ecm_model.py                # ESCParams, OCVModel, Coulomb counting, IIR RC & hysteresis forward pass
│   ├── ocv_id.py                   # LG HG2 anchored OCV(z, T) & linear entropic fit
│   ├── param_id.py                 # Variable Projection (DE + Nelder-Mead + QR-BVLS) for LG HG2
│   ├── diagnostics.py              # Drive-cycle audit, time-constant checks & 4-panel residual plots
│   ├── benchmark.py                # LG HG2 Arrhenius LUT, self-heating ablation & summary figures
│   ├── a123_ocv_id.py              # CALCE A123 anchored OCV(z, T) & Arbin Step_Index mapping
│   ├── a123_param_id.py            # Variable Projection identification & validation for CALCE A123
│   └── chemistry_benchmark.py      # NMC vs. LFP observability, impedance & model comparison
├── results/
│   ├── models/                     # Exported OCV (.npz) and ESC parameter sets (.json)
│   └── figures/                    # Diagnostic and benchmark plots (.png)
├── pyproject.toml
└── requirements.txt
```

---

## Setup & Reproduction

### 1. Environment Installation
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
pip install -e .
```

### 2. Datasets
Raw datasets are excluded from Git due to file size. Download and extract into `data/raw/`:
* **LG 18650HG2 (NMC):** Phillip Kollmeyer, *LG 18650HG2 Li-ion Battery Data and Example Deep Neural Network xEV SOC Estimator Script*, Mendeley Data (`doi:10.17632/b5mj79w5w9.2`) → extract temperature folders (`n20degC`–`40degC`) into `data/raw/lghg2/`.
* **A123 APR18650M1A (LFP):** University of Maryland CALCE Battery Research Group (*A123 18650* Low-Current OCV & DST/US06/FUDS at 0 °C, 25 °C, 40 °C) → extract folders into `data/raw/calce_a123/`.

### 3. Run the Full Pipeline
```bash
# Chemistry A: LG HG2 (NMC)
python -m src.ocv_id
python -m src.param_id
python -m src.benchmark

# Chemistry B: CALCE A123 (LFP)
python -m src.a123_ocv_id
python -m src.a123_param_id

# Head-to-Head NMC vs. LFP Comparison
python -m src.chemistry_benchmark
```

---

## Next Steps (Roadmap)
* **Closed-Loop State Estimation:** Plug the exported `lghg2` and `a123` `ESC-2` models into an Extended Kalman Filter (EKF) and Sigma-Point Kalman Filter (SPKF) to directly compare SOC convergence across NMC's sloped OCV and LFP's flat plateau.
* **Electro-Thermal Coupling:** Pair the Arrhenius lookup table with a 2-state core/surface thermal model ($T_{\text{core}}, T_{\text{surface}}$) to close the remaining sub-zero `US06` self-heating gap.
* **Cell-to-Cell Generalization:** Validate the `A1-007` LFP parameter set zero-shot on sibling cell `A1-008`.